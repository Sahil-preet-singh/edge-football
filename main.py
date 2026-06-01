import cv2
import time
from pathlib import Path
from ultralytics import YOLO
from video_pipeline import VideoPipeLine
from dataBase import create_database
from dataBase import save_play

def mock_formation_erkennung(spieler_daten):
    # time.sleep(0.01)
    return "Shotgun"

def spieler_erkennung(frame, model):
    results = model.predict(frame, conf=0.57, verbose=False, imgsz=640, device="mps")
    
    spieler_daten = []
    
    for box in results[0].boxes:
        clase_id = int(box.cls[0])
        x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
        
        centro_x = (x_min + x_max) / 2
        centro_y = (y_min + y_max) / 2
        
        spieler_daten.append({
            "id": clase_id,
            "x": centro_x,
            "y": centro_y
        })
        
    annotated_frame = results[0].plot()
    
    return spieler_daten, annotated_frame

def main():
    create_database()

    base_dir = Path(__file__).resolve().parent
    video_path = base_dir / "videos" / "wide-clip-135.mp4"
    model_path = base_dir / "models" / "weights" / "best.pt"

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

        # save_play(
        #     formation=formation,
        #     route_type="Unknown",
        #     timestamp=current_time
        # )

        cv2.putText(frame_yolo, f"Formation: {formation}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

        cv2.imshow("EdgeML American Football - Main Loop", frame_yolo)

        processed_frames += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    pipeline.stop()
    cv2.destroyAllWindows()

    end_time = time.time()
    elapsed_time = end_time - initial_time

    print(f"Framerate: {processed_frames / elapsed_time:.2f} FPS")

if __name__ == "__main__":
    main()