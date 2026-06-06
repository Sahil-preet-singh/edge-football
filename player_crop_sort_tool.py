import os
import shutil
import cv2
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent
    raw_dir = base_dir / "dataset" / "player_crops"
    legible_dir = base_dir / "dataset" / "legible"
    ilegible_dir = base_dir / "dataset" / "ilegible"

    os.makedirs(legible_dir, exist_ok=True)
    os.makedirs(ilegible_dir, exist_ok=True)

    images = list(raw_dir.glob("*.jpg"))
    print(f"Classifying {len(images)} images.")
    print("CONTROLS: '1' for Legible | '2' for Ilegible | '3' for Skip | 'q' for Quit")

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None: continue
        
        img_show = cv2.resize(img, (520, 520), interpolation=cv2.INTER_LINEAR)
        cv2.imshow("Sorter", img_show)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('1'):
            shutil.move(str(img_path), str(legible_dir / img_path.name))
        elif key == ord('2'):
            shutil.move(str(img_path), str(ilegible_dir / img_path.name))
        elif key == ord('3'):
            continue
        elif key == ord('q'):
            print("Quiting sorter...")
            break
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()