import queue
import shutil
import threading
from pathlib import Path

import cv2
import easyocr
import torch
from ultralytics import YOLO

def resolve_inference_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return 0

    return "cpu"

def prepare_legible_crop_dir(base_dir):
    output_dir = base_dir / "ocr_real_runs" / "legible_player_crops"
    if output_dir.exists(): shutil.rmtree(output_dir)

    output_dir.mkdir(parents = True, exist_ok = True)

    return output_dir

def get_model_class_names(model):
    names = getattr(model, "names", {})
    if isinstance(names, dict): return {int(key): value for key, value in names.items()}

    return {index: value for index, value in enumerate(names)}

def crop_torso_from_box(frame, box):
    x_min, y_min, x_max, y_max = map(int, box)
    frame_height, frame_width = frame.shape[:2]
    box_width, box_height = x_max - x_min, y_max - y_min

    if box_width <= 0 or box_height <= 0: return None

    left = int(x_min + box_width * 0.15)
    right = int(x_max - box_width * 0.15)
    top = int(y_min + box_height * 0.10)
    bottom = int(y_min + box_height * 0.70)

    if left >= right or top >= bottom:
        left, top, right, bottom = x_min, y_min, x_max, y_max

    left, top = max(0, left), max(0, top)
    right, bottom = min(frame_width, right), min(frame_height, bottom)

    if left >= right or top >= bottom: return None

    crop = frame[top: bottom, left: right]
    return crop if crop.size > 0 else None

def crop_torso_with_pose(player_crop, pose_model, device):
    results = pose_model.predict(player_crop, verbose=False, device=device)

    if not results: return crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0]))
    
    keypoints = results[0].keypoints
    if keypoints is None or keypoints.xy is None or len(keypoints.xy) == 0:
        return crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0]))

    first_person_keypoints = keypoints.xy[0].cpu().numpy()
    if first_person_keypoints.shape[0] < 13:
        return crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0]))

    torso_points = [first_person_keypoints[5], first_person_keypoints[6], first_person_keypoints[11], first_person_keypoints[12]]
    valid_points = [point for point in torso_points if point[0] > 0 and point[1] > 0]

    if len(valid_points) < 3:
        return crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0]))

    xs, ys = [point[0] for point in valid_points], [point[1] for point in valid_points]
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))
    
    box_width, box_height = x_max - x_min, y_max - y_min
    pad_x, pad_y = int(box_width * 0.12), int(box_height * 0.10)

    x1, x2 = max(0, x_min - pad_x), min(player_crop.shape[1], x_max + pad_x)
    y1, y2 = max(0, y_min - pad_y), min(player_crop.shape[0], y_max + pad_y)

    if x1 >= x2 or y1 >= y2:
        return crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0]))

    torso_crop = player_crop[y1: y2, x1: x2]

    return torso_crop if torso_crop.size > 0 else crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0]))

def classify_legibility(torso_crop, legibility_model, device):
    results = legibility_model.predict(torso_crop, verbose=False, imgsz=224, device=device)
    if not results: return False, None, 0.0

    probs = results[0].probs
    if probs is None: return False, None, 0.0

    class_index = int(probs.top1)
    confidence = float(probs.top1conf.item())
    class_names = get_model_class_names(legibility_model)
    predicted_label = str(class_names.get(class_index, class_index))

    return predicted_label.lower() == "legible", predicted_label, confidence

def recognize_number_with_ocr(reader, torso_crop):
    results = reader.readtext(torso_crop, allowlist="0123456789")
    if not results: return None

    return max(results, key = lambda item: item[2])

def save_legible_crop(output_dir, torso_crop, frame_index, detection_index, track_id):
    safe_track_id = track_id if track_id is not None else -1
    crop_name = f"frame_{frame_index:06d}_track_{safe_track_id:03d}_det_{detection_index:02d}.jpg"
    crop_path = output_dir / crop_name
    cv2.imwrite(str(crop_path), torso_crop)

    return crop_path

class OCRAnalysisPipeline:
    def __init__(self, base_dir, legibility_model_path, pose_model_path, shared_cache, max_queue_size=8):
        self.base_dir = Path(base_dir)
        self.legibility_model_path = Path(legibility_model_path)
        self.pose_model_path = Path(pose_model_path)
        self.output_dir = prepare_legible_crop_dir(self.base_dir)
        self.device = resolve_inference_device()
        self.stop_requested = False
        self.queue = queue.Queue(maxsize=max_queue_size)
        self.worker = None
        
        # Referencia al caché de main.py
        self.shared_cache = shared_cache

        self.legibility_model = YOLO(str(self.legibility_model_path))
        self.pose_model = YOLO(str(self.pose_model_path))
        self.ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def start(self):
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

        return self

    def submit(self, frame_index, frame, players):
        if self.stop_requested: return
        
        try:
            self.queue.put_nowait((frame_index, frame.copy(), players))
        except queue.Full:
            pass

    def stop(self):
        self.stop_requested = True
        if self.worker is not None: self.worker.join(timeout=2.0)

    def _run(self):
        while not self.stop_requested or not self.queue.empty():
            try:
                frame_index, frame, players = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue

            for detection_index, player in enumerate(players):
                player_crop = crop_torso_from_box(frame, player["box"])
                if player_crop is None: continue

                torso_crop = crop_torso_with_pose(player_crop, self.pose_model, self.device)
                if torso_crop is None: continue

                is_legible, _, _ = classify_legibility(torso_crop, self.legibility_model, self.device)
                if not is_legible: continue

                track_id = player.get("tracking_id", -1)
                
                crop_path = save_legible_crop(self.output_dir, torso_crop, frame_index, detection_index, track_id)
                ocr_result = recognize_number_with_ocr(self.ocr_reader, torso_crop)

                if ocr_result is None:
                    print(f"[OCR] {crop_path.name} -> No number recognized")
                    continue

                _, recognized_text, ocr_confidence = ocr_result
                
                if len(recognized_text) > 2:
                    print(f"[OCR] {crop_path.name} -> Ignorado, demasiado largo ({recognized_text})")
                    continue

                print(f"\033[38;5;82m[OCR] {crop_path.name} -> {recognized_text} (confidence {ocr_confidence:.2%})\033[0m")

                if track_id != -1 and track_id is not None:
                    current_cache = self.shared_cache.get(track_id)
                    
                    if not current_cache or ocr_confidence > current_cache["confidence"]:
                        self.shared_cache[track_id] = {
                            "jersey": recognized_text,
                            "confidence": ocr_confidence
                        }
                        print(f"\033[38;5;202m[CACHÉ UPDATE] ID {track_id} has now jersey #{recognized_text} with conf: {ocr_confidence:.2f}\033[0m")
