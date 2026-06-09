from ultralytics import YOLO
from pathlib import Path

def main():
    dataset_path = Path(__file__).resolve().parent.parent / "datasets" / "dataset-formation-cropped"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    model = YOLO("yolov8n-cls.pt")

    print("Beginnen mit dem Training...")

    model.train(
        data = str(dataset_path),
        epochs = 50,
        batch = 16,
        imgsz = 640,
        patience = 15,
        name = "formation_model_v2",
        project = "formation_training_results",
        device = "mps",

        fliplr = 0.0,        
        hsv_h = 0.1,         
        hsv_s = 0.5,        
        hsv_v = 0.5,         
        auto_augment = "randaugment"
    )

    print("Training abgeschlossen!")

if __name__ == "__main__":
    main()