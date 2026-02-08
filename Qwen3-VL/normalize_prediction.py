# normalize_predjson_1000_to_pixels.py
# Converts pred_qwen3vl_ollama_cleaned.json bboxes from 0..1000 space -> pixel xyxy
# Writes a NEW file (does NOT touch your dataset images folder).

import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

PRED_IN  = Path("pred_qwen3vl_ollama_cleaned.json")
PRED_OUT = Path("pred_qwen3vl_ollama_pixel_xyxy.json")

IMG_DIR  = Path(r"data\data_new_yolo\valid\images")  # READ ONLY images to get W,H

FORCE_1000_NORM = True  # set False to auto-detect (but you asked normalize in 1000, so True)

def is_1000_norm_box(b):
    try:
        vals = list(map(float, b))
        return (min(vals) >= -1e-6) and (max(vals) <= 1000.5)
    except Exception:
        return False

def clamp_int(v, lo, hi):
    return max(lo, min(int(round(v)), hi))

def main():
    data = json.loads(PRED_IN.read_text(encoding="utf-8"))
    preds = data.get("predictions", data)

    if not isinstance(preds, dict):
        raise ValueError("Expected dict under key 'predictions' or a dict at top-level.")

    out_preds = {}
    stats = {
        "total_images": 0,
        "total_dets_in": 0,
        "total_dets_out": 0,
        "missing_images": 0,
        "scaled_boxes": 0,
        "kept_boxes": 0,
        "dropped_invalid": 0,
    }

    for fname, dets in tqdm(preds.items(), desc="Normalize 1000->px"):
        stats["total_images"] += 1

        img_path = IMG_DIR / fname
        if not img_path.exists():
            stats["missing_images"] += 1
            out_preds[fname] = []
            continue

        with Image.open(img_path) as im:
            W, H = im.size

        out_list = []
        if not isinstance(dets, list):
            out_preds[fname] = out_list
            continue

        for det in dets:
            if not isinstance(det, dict):
                stats["dropped_invalid"] += 1
                continue

            label = str(det.get("label", "")).strip().lower()
            b = det.get("bbox", None)
            if not (isinstance(b, list) and len(b) == 4):
                stats["dropped_invalid"] += 1
                continue

            stats["total_dets_in"] += 1
            x1, y1, x2, y2 = map(float, b)

            # --- normalize from 0..1000 to pixel ---
            do_scale = FORCE_1000_NORM or is_1000_norm_box([x1, y1, x2, y2])
            if do_scale:
                x1 = x1 * W / 1000.0
                x2 = x2 * W / 1000.0
                y1 = y1 * H / 1000.0
                y2 = y2 * H / 1000.0
                stats["scaled_boxes"] += 1
            else:
                stats["kept_boxes"] += 1

            # clamp + validate
            x1i = clamp_int(x1, 0, W - 1)
            x2i = clamp_int(x2, 0, W - 1)
            y1i = clamp_int(y1, 0, H - 1)
            y2i = clamp_int(y2, 0, H - 1)

            if x2i <= x1i or y2i <= y1i:
                stats["dropped_invalid"] += 1
                continue

            out_list.append({"label": label, "bbox": [x1i, y1i, x2i, y2i]})
            stats["total_dets_out"] += 1

        out_preds[fname] = out_list

    out_payload = {
        "meta": {
            "source": str(PRED_IN),
            "image_dir": str(IMG_DIR),
            "bbox_format": "xyxy_pixel_int",
            "converted_from": "0..1000_norm (forced)" if FORCE_1000_NORM else "auto-detect 0..1000_norm",
        },
        "predictions": out_preds,
        "stats": stats,
    }

    PRED_OUT.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {PRED_OUT}")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
