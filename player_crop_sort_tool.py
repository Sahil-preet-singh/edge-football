import os
import shutil
import cv2
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent
    raw_dir = base_dir / "dataset" / "player_crops"
    legible_dir = base_dir / "dataset" / "legible"
    ilegible_dir = base_dir / "dataset" / "ilegible"
    dataset_dir = Path.home() / "Downloads" / "training_torso_imgs"

    os.makedirs(legible_dir, exist_ok=True)
    os.makedirs(ilegible_dir, exist_ok=True)

    folder_to_filter = input("Folder to filter: ")

    if str(folder_to_filter) == "raw_data":
        images = list(raw_dir.glob("*.jpg"))
    elif str(folder_to_filter) == "dataset":
        dataset_legible_dirs = [
            dataset_dir / "train" / "legible",
            dataset_dir / "val" / "legible",
        ]
        images = [
            image_path
            for legible_dir in dataset_legible_dirs
            if legible_dir.exists()
            for image_path in legible_dir.rglob("*")
            if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    else:
        print("Invalid folder. Please choose 'raw_data' or 'dataset'.")
        return
    
    print(f"Classifying {len(images)} images.")
    if str(folder_to_filter) == "dataset":
        print("CONTROLS: '1' for Delete | '2' for Skip | 'q' for Quit")
    else:
        print("CONTROLS: '1' for Legible | '2' for Ilegible | '3' for Skip | 'q' for Quit")

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None: continue
        
        img_show = cv2.resize(img, (520, 520), interpolation=cv2.INTER_LINEAR)
        cv2.imshow("Sorter", img_show)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'):
            print("Quiting sorter...")
            break
        if str(folder_to_filter) == "dataset":
            if key == ord('1'):
                os.remove(img_path)
            elif key == ord('2'):
                continue
        else:
            if key == ord('1'):
                shutil.move(str(img_path), str(legible_dir / img_path.name))
            elif key == ord('2'):
                shutil.move(str(img_path), str(ilegible_dir / img_path.name))
            elif key == ord('3'):
                continue
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()