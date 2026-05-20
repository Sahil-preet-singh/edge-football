import cv2
import time
from video_pipeline import VideoPipeLine

def mock_formation_erkennung(frame):
    time.sleep(0.01)
    return "Shotgun"

def mock_spieler_erkennung(frame):
    time.sleep(0.01)
    return [{"id": 12, "x": 100, "y": 300}]

def main():
    video_path = "videos/wide-clip-135.mp4"

    print("Starting video pipeline...")

    pipeline = VideoPipeLine(video_path = video_path).start()

    time.sleep(1.0)

    processed_frames = 0
    initial_time = time.time()

    while pipeline.more():
        frame = pipeline.read()

        formation = mock_formation_erkennung(frame)
        spieler = mock_spieler_erkennung(frame)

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