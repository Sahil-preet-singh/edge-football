#!/usr/bin/env python3
import cv2
import time
from video_pipeline import VideoPipeLine
from dataBase import create_database
from dataBase import save_play

def mock_formation_erkennung(frame):
    time.sleep(0.01)
    return "Shotgun"

def mock_spieler_erkennung(frame):
    time.sleep(0.01)
    return [{"id": 12, "x": 100, "y": 300}]

def main():

    # Datenbank initialisieren
    create_database()

    video_path = "/home/ayman/infproj/wide-clip135.mp4"

    print("Starting video pipeline...")

    pipeline = VideoPipeLine(video_path = video_path).start()

    time.sleep(1.0)

    processed_frames = 0
    initial_time = time.time()

    while pipeline.more():
        frame = pipeline.read()
        
        if frame is None: break

        formation = mock_formation_erkennung(frame)
        spieler = mock_spieler_erkennung(frame)

        current_time = time.strftime("%Y-%m-%d %H:%M:%S")
        
        # Play speichern
        save_play(
            formation=formation,
            route_type="Unknown",
            timestamp=current_time
        )

        cv2.putText(frame, f"Formation: {formation}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

        cv2.imshow("EdgeML American Football - Main Loop", frame)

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