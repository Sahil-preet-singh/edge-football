import cv2
import time
from pathlib import Path
from ultralytics import YOLO
from video_pipeline import VideoPipeLine
from dataBase import DatabasePipeline

#BGR Format
CLASS_COLORS = {
    0: (36, 204, 255),   # 0: Center
    1: (94, 3, 252),     # 1: Defense 
    2: (219, 252, 3),    # 2: Ofense 
    3: (255, 179, 0),    # 3: QB  
    4: (46, 164, 255)    # 4: Referee
}

def mock_formation_erkennung(spieler_daten):
    return "Shotgun"

def spieler_erkennung(frame, model):
    results = model.track(frame, conf=0.479, persist=True, verbose=False, imgsz=320, device="mps", tracker="bytetrack.yaml")
    
    spieler_daten = []
    annotated_frame = frame.copy()
    
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy()

        for box, cls, track_id in zip(boxes, clss, track_ids):
            clase_id = int(cls)
            track_id = int(track_id)
            x_min, y_min, x_max, y_max = map(int, box)
            
            centro_x = (x_min + x_max) / 2
            centro_y = (y_min + y_max) / 2
            
            spieler_daten.append({
                "id": clase_id,
                "track_id": track_id,
                "x": centro_x,
                "y": centro_y
            })
            
            color = CLASS_COLORS.get(clase_id, (0, 255, 255))
            
            cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), color, 3)
            cv2.putText(annotated_frame, f"ID: {track_id}", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 3)
            
    return spieler_daten, annotated_frame

def main():
    db = DatabasePipeline().start()

    base_dir = Path(__file__).resolve().parent
    video_path = base_dir / "videos" / "wide-clip-008.mp4"
    model_path = base_dir / "models" / "spielererkennung" / "v3" / "weights" / "best.pt"

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
        
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = YOLO(str(model_path))

    print("Starting video pipeline...")

    pipeline = VideoPipeLine(video_path = str(video_path)).start()

    time.sleep(1.0)

    processed_frames = 0
    initial_time = time.time()

    while True:
        if not pipeline.more():
            time.sleep(0.01)
            
            if pipeline.stopped:
                break
            else:
                time.sleep(0.01)
                continue

        frame = pipeline.read()
        
        if frame is None: break

        spieler, frame_yolo = spieler_erkennung(frame, model)
        formation = mock_formation_erkennung(spieler)

        current_time = time.strftime("%Y-%m-%d %H:%M:%S")

        db.save_play(
            formation=formation,
            route_type="Unknown",
            timestamp=current_time
        )

        cv2.putText(frame_yolo, f"Formation: {formation}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

        cv2.imshow("EdgeML American Football - Main Loop", frame_yolo)

        processed_frames += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    pipeline.stop()
    db.stop()
    cv2.destroyAllWindows()

    end_time = time.time()
    elapsed_time = end_time - initial_time

    print(f"Framerate: {processed_frames / elapsed_time:.2f} FPS")

if __name__ == "__main__":
    main()