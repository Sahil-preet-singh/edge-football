import random
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from data_base import DatabasePipeline
from data_class import GameData, PlayData, PlayerData, RouteData, TrackingPoint
from ocr_pipeline import OCRAnalysisPipeline
from video_pipeline import VideoPipeLine

# BGR
CLASS_COLORS = {
    0: (36, 204, 255), # Center
    1: (94, 3, 252),   # Defense
    2: (219, 252, 3),  # Offense
    3: (255, 179, 0),  # Quarterback
    4: (46, 164, 255), # Referee
}

BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "videos" / "wide-clip-002.mp4"
PLAYER_MODEL_PATH = BASE_DIR / "models" / "spielererkennung" / "v4" / "weights" / "best.pt"
LEGIBILITY_MODEL_PATH = BASE_DIR / "models" / "lesbarkeit" / "v1" / "weights" / "best.pt"
POSE_MODEL_PATH = BASE_DIR / "yolo11n-pose.pt"

def mock_formation_erkennung(spieler_daten):
    return "Shotgun"

def mock_route_erkennung(play_id, spieler_liste):
    routes = ["Fly", "slant", "out"]
    result = []
    for pid in spieler_liste:
        result.append(RouteData(
                play_id = play_id, 
                tracking_id = pid, 
                route_type = random.choice(routes)
            )
        )

    return result

def resolve_inference_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return "cpu"

def spieler_erkennung(frame, model, shared_cache):
    results = model.track(
        frame, conf=0.479, persist=True, verbose=False, imgsz=320, 
        device=resolve_inference_device(), tracker="botsort.yaml"
    )

    spieler_daten = []
    annotated_frame = frame.copy()

    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return spieler_daten, annotated_frame

    boxes = results[0].boxes.xyxy.cpu().numpy()
    clss = results[0].boxes.cls.cpu().numpy() if results[0].boxes.cls is not None else [0] * len(boxes)
    track_ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else [None] * len(boxes)

    for index, (box, cls, track_id) in enumerate(zip(boxes, clss, track_ids)):
        class_id = int(cls)
        track_id = int(track_id) if track_id is not None else None
        x_min, y_min, x_max, y_max = map(int, box)

        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2

        jersey = None
        if track_id is not None and track_id in shared_cache:
            if shared_cache[track_id]["confidence"] >= 0.50:
                jersey = shared_cache[track_id]["jersey"]

        player_role, team_side = "Unknown", "Unknown"

        match class_id:
            case 0:
                player_role = "Center"
                team_side = "Offense"
            case 1:
                player_role = "Defenser"
                team_side = "Defense"
            case 2:
                player_role = "Attacker"
                team_side = "Offense"
            case 3:
                player_role = "Quarterback"
                team_side = "Offense"
            case 4:
                player_role = "Referee"
                team_side = "Referee"
            case _:
                player_role = "Unknown"
                team_side = "Unknown"

        spieler_daten.append({
            "tracking_id": track_id,
            "jersey_number": jersey,
            "player_role": player_role,
            "team_side": team_side,
            "index": index,
            "box": (x_min, y_min, x_max, y_max),
            "x": center_x,
            "y": center_y,
        })

        color = CLASS_COLORS.get(class_id, (0, 255, 255))
        label = f"#{jersey}" if jersey else (f"ID: {track_id}" if track_id is not None else f"Det: {index}")

        cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), color, 3)
        cv2.putText(annotated_frame, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 3)

    return spieler_daten, annotated_frame

def main():
    db = DatabasePipeline().start()

    if not VIDEO_PATH.exists(): raise FileNotFoundError(f"Video file not found: {VIDEO_PATH}")
    if not PLAYER_MODEL_PATH.exists(): raise FileNotFoundError(f"Model file not found: {PLAYER_MODEL_PATH}")
    if not LEGIBILITY_MODEL_PATH.exists(): raise FileNotFoundError(f"Legibility model file not found: {LEGIBILITY_MODEL_PATH}")
    if not POSE_MODEL_PATH.exists(): raise FileNotFoundError(f"Pose model file not found: {POSE_MODEL_PATH}")

    player_model = YOLO(str(PLAYER_MODEL_PATH))

    # Struktur: { tracking_id: {"jersey": "96", "confidence": 0.85} }
    shared_cache = {}

    ocr_pipeline = OCRAnalysisPipeline(
        base_dir = BASE_DIR,
        legibility_model_path = LEGIBILITY_MODEL_PATH,
        pose_model_path = POSE_MODEL_PATH,
        shared_cache = shared_cache 
    ).start()

    print("Starting video pipeline...")
    pipeline = VideoPipeLine(video_path=str(VIDEO_PATH)).start()
    time.sleep(1.0)

    game_id, play_id_counter = 1, 1
    current_play_id = None
    db.save_game(GameData(
            game_id = game_id, 
            date = time.strftime("%Y-%m-%d"),
            video = VIDEO_PATH.name
        )
    )

    tracked_players_cache = {}
    processed_frames = 0
    initial_time = time.time()
    last_formation = None

    while True:
        if not pipeline.more():
            time.sleep(0.01)

            if pipeline.stopped: break

            continue

        frame = pipeline.read()
        if frame is None: break

        processed_frames += 1

        spieler, frame_yolo = spieler_erkennung(frame, player_model, shared_cache)
        formation = mock_formation_erkennung(spieler)

        if last_formation is None or formation != last_formation:
            current_play_id = play_id_counter

            # db.save_play(PlayData(
            #         play_id = current_play_id, 
            #         game_id = game_id,
            #         timestamp = time.strftime("%Y-%m-%d %H:%M:%S"),
            #         formation = formation
            #     )
            # )
            
            last_formation = formation
            # play_id_counter += 1

        tracking_batch = []
        players_needing_ocr = []

        for s in spieler:
            player_id = s["tracking_id"]
            if player_id is None: continue

            cache_entry = shared_cache.get(player_id)
            if not cache_entry or cache_entry["confidence"] < 0.50:
                players_needing_ocr.append(s)

            if player_id not in tracked_players_cache:
                tracked_players_cache[player_id] = {
                    "jersey_number": s["jersey_number"],
                    "player_role": s["player_role"],
                    "team_side": s["team_side"]
                }
            else:
                if s["jersey_number"] is not None:
                    tracked_players_cache[player_id]["jersey_number"] = s["jersey_number"]
                
                current_role = tracked_players_cache[player_id]["player_role"]
                new_role = s["player_role"]
                
                if new_role in ["Center", "Quarterback"]:
                    tracked_players_cache[player_id]["player_role"] = new_role
                    tracked_players_cache[player_id]["team_side"] = s["team_side"]
                elif current_role == "Unknown" and new_role != "Unknown":
                    tracked_players_cache[player_id]["player_role"] = new_role
                    tracked_players_cache[player_id]["team_side"] = s["team_side"]

            if current_play_id is not None:
                tracking_batch.append(TrackingPoint(
                        tracking_id = player_id, 
                        play_id = current_play_id, 
                        frame_id = processed_frames,
                        x_coord = s["x"],
                        y_coord = s["y"]
                    )
                )

        if tracking_batch:
            db.save_tracking_batch(tracking_batch)

        if processed_frames % 5 == 0 and len(players_needing_ocr) > 0:
            ocr_pipeline.submit(processed_frames, frame, players_needing_ocr)

        cv2.putText(frame_yolo, f"Formation: {formation}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
        cv2.imshow("EdgeML meets American Football", frame_yolo)

        if cv2.waitKey(1) & 0xFF == ord("q"): break

    print("analyzing routes run...")
    end_routes = mock_route_erkennung(current_play_id or 1, list(tracked_players_cache.keys()))
    for r in end_routes: db.save_route(r)

    print("Saving final player profiles to Database...")
    for track_id, data in tracked_players_cache.items():
        db.save_player(PlayerData(
            tracking_id = track_id,
            jersey_number = data["jersey_number"],
            player_role = data["player_role"],
            team_side = data["team_side"]
        ))

    pipeline.stop()
    ocr_pipeline.stop()
    db.stop()
    cv2.destroyAllWindows()

    print("\n--- DONE ---")
    print("Frames:", processed_frames)
    print("Players:", len(tracked_players_cache))
    print("FPS:", processed_frames / (time.time() - initial_time))
    print("Play ID:", current_play_id)

if __name__ == "__main__":
    main()