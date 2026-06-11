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

def prepare_directories(base_dir):
    legible_dir = base_dir / "ocr_real_runs" / "legible_player_crops"
    analysis_dir = base_dir / "ocr_real_runs" / "ocr_analisis"
    
    for d in (legible_dir, analysis_dir):
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    return legible_dir, analysis_dir

def get_model_class_names(model):
    names = getattr(model, "names", {})
    if isinstance(names, dict): return {int(k): v for k, v in names.items()}
    return {i: v for i, v in enumerate(names)}

def crop_torso_from_box(frame, box):
    x_min, y_min, x_max, y_max = map(int, box)
    h, w = frame.shape[:2]
    bw, bh = x_max - x_min, y_max - y_min

    if bw <= 0 or bh <= 0: return None

    l = max(0, int(x_min + bw * 0.10))
    r = min(w, int(x_max - bw * 0.10))
    
    t = max(0, int(y_min + bh * 0.15))
    b = min(h, int(y_min + bh * 0.625))

    if l >= r or t >= b: return None

    crop = frame[t:b, l:r]
    return crop if crop.size > 0 else None

def crop_torso_with_pose(player_crop, pose_model, device):
    results = pose_model.predict(player_crop, verbose=False, device=device)

    def fallback():
        return crop_torso_from_box(player_crop, (0, 0, player_crop.shape[1], player_crop.shape[0])), "bbox"

    if not results: return fallback()
    
    keypoints = results[0].keypoints
    if keypoints is None or keypoints.xy is None or len(keypoints.xy) == 0: return fallback()

    kp = keypoints.xy[0].cpu().numpy()
    if kp.shape[0] < 13: return fallback()

    torso_points = [kp[5], kp[6], kp[11], kp[12]]
    valid_points = [p for p in torso_points if p[0] > 0 and p[1] > 0]

    if len(valid_points) < 3: return fallback()

    xs, ys = [p[0] for p in valid_points], [p[1] for p in valid_points]
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))
    
    bw, bh = x_max - x_min, y_max - y_min
    
    pad_x, pad_y = int(bw * 0.25), int(bh * 0.25)

    x1, x2 = max(0, x_min - pad_x), min(player_crop.shape[1], x_max + pad_x)
    y1, y2 = max(0, y_min - pad_y), min(player_crop.shape[0], y_max + pad_y)

    if x1 >= x2 or y1 >= y2: return fallback()

    torso_crop = player_crop[y1:y2, x1:x2]
    return (torso_crop, "pose") if torso_crop.size > 0 else fallback()

def classify_legibility(torso_crop, legibility_model, device):
    results = legibility_model.predict(torso_crop, verbose=False, imgsz=224, device=device)
    if not results or results[0].probs is None: return False, None, 0.0

    probs = results[0].probs
    class_idx = int(probs.top1)
    conf = float(probs.top1conf.item())
    names = get_model_class_names(legibility_model)
    label = str(names.get(class_idx, class_idx))

    return label.lower() == "legible", label, conf

def perform_ocr(reader, torso_crop):
    results = reader.readtext(
        torso_crop, 
        allowlist="0123456789", 
        decoder="beamsearch", 
        beamWidth=8, 
        mag_ratio=2.5, 
        contrast_ths=0.25, 
        adjust_contrast=0.7, 
        width_ths=1.2, 
        min_size=5,
        text_threshold=0.75,
        low_text=0.5,
        add_margin=0.2
    )

    if not results: return None, None
    best = max(results, key=lambda i: i[2])
    return results, best

def save_raw_crop(output_dir, torso_crop, frame_index, detection_index, track_id, crop_method, ocr_text):
    safe_track_id = track_id if track_id is not None else -1

    display_text = ocr_text if ocr_text else "None"
    
    # name = f"frame_{frame_index:06d}_track_{safe_track_id:03d}_det_{detection_index:02d}_{crop_method}-{display_text}.jpg"

    name = f"det_{detection_index:02d}_{crop_method}-{display_text}.jpg"

    path = output_dir / name

    cv2.imwrite(str(path), torso_crop)

    return path

def flush_ocr_visual_logs(analysis_dir, logs):
    for entry in logs:
        img = entry["image"].copy()
        
        for bbox, text, score in entry["all_results"]:
            tl = tuple(map(int, bbox[0]))
            br = tuple(map(int, bbox[2]))
            cv2.rectangle(img, tl, br, (0, 0, 255), 2)
            cv2.putText(img, f"{text} ({score:.2f})", tl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        if entry["best_result"]:
            btl = tuple(map(int, entry["best_result"][0][0]))
            bbr = tuple(map(int, entry["best_result"][0][2]))
            cv2.rectangle(img, btl, bbr, (0, 255, 0), 2)
            
        path = analysis_dir / entry["filename"]
        cv2.imwrite(str(path), img)
    
    print(f"[OCR] Flushed {len(logs)} OCR analysis images to disk.")

class OCRAnalysisPipeline:
    def __init__(self, base_dir, legibility_model_path, pose_model_path, shared_cache, max_queue_size=8):
        self.base_dir = Path(base_dir)
        self.legibility_model_path = Path(legibility_model_path)
        self.pose_model_path = Path(pose_model_path)
        self.legible_dir, self.analysis_dir = prepare_directories(self.base_dir)
        self.device = resolve_inference_device()
        self.stop_requested = False
        self.queue = queue.Queue(maxsize=max_queue_size)
        self.worker = None
        self.shared_cache = shared_cache
        self.visual_logs = [] 

        self.legibility_model = YOLO(str(self.legibility_model_path))
        self.pose_model = YOLO(str(self.pose_model_path))
        self.ocr_reader = easyocr.Reader(["en"], gpu=True, verbose=False)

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
        flush_ocr_visual_logs(self.analysis_dir, self.visual_logs)

    def _run(self):
        while not self.stop_requested or not self.queue.empty():
            try:
                frame_index, frame, players = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue

            for detection_index, player in enumerate(players):
                player_crop = crop_torso_from_box(frame, player["box"])
                if player_crop is None: continue

                torso_crop, crop_method = crop_torso_with_pose(player_crop, self.pose_model, self.device)
                if torso_crop is None: continue

                is_legible, _, _ = classify_legibility(torso_crop, self.legibility_model, self.device)
                if not is_legible: continue

                track_id = player.get("tracking_id", -1)
                
                all_res, best_res = perform_ocr(self.ocr_reader, torso_crop)

                ocr_text = None
                if best_res is not None:
                    ocr_text = best_res[1]

                raw_path = save_raw_crop(self.legible_dir, torso_crop, frame_index, detection_index, track_id, crop_method, ocr_text)

                if all_res is not None:
                    self.visual_logs.append({
                        "filename": raw_path.name,
                        "image": torso_crop,
                        "all_results": all_res,
                        "best_result": best_res
                    })

                if best_res is None:
                    print(f"[OCR] {raw_path.name} -> No number recognized")
                    continue

                _, text, conf = best_res
                if len(text) > 2:
                    print(f"[OCR] {raw_path.name} -> Ignored, too long ({text})")
                    continue

                print(f"\033[38;5;82m[OCR] {raw_path.name} -> {text} (confidence {conf:.2%})\033[0m")

                if track_id != -1 and track_id is not None:
                    cache = self.shared_cache.get(track_id)
                    if not cache or conf > cache["confidence"]:
                        self.shared_cache[track_id] = {"jersey": text, "confidence": conf}
                        print(f"\033[38;5;202m[CACHE UPDATE] ID {track_id} has now jersey #{text} with conf: {conf:.2f}\033[0m")