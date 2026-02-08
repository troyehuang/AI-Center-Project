import os, sys, json, re, time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
from tqdm import tqdm
from ollama import chat

# -------------------------- 
# CONFIG
# -------------------------- 
LABEL_OPTIONS = [
    "objects","PC","bathtub","bench","bike stand","bin","cabinet","ceiling light","column","couch",
    "dishwasher","display","drier","elevator","fire extinguisher","grating","hanger","heating",
    "inner door","inner window","kitchen","ladder","lamp","letterbox","mirror","outer door",
    "outer wall","outlet","paper dispenser","partition","shelf","sign","sink","stairs","switch",
    "urinal","whiteboard","window"
]

PROMPT = (
    "Detect all objects with bounding boxes.\n"
    f"Allowed labels: {LABEL_OPTIONS}\n"
    "Return ONLY valid JSON array (no markdown, no explanation, no extra text).\n"
    'Format: [{"bbox":[x_min,y_min,x_max,y_max],"label":"..."}]\n'
    "Rules:\n"
    "- bbox must be integers\n"
    "- bbox order MUST be [x_min,y_min,x_max,y_max]\n"
    "- bbox MUST be in ABSOLUTE PIXEL coordinates for the original image (top-left origin)\n"
    "- DO NOT normalize to 0..1 or 0..1000\n"
    "- use key name exactly: bbox (not bbox_2d)\n"
    "- label must be exactly one of Allowed labels\n"
)

# -------------------------- 
# HELPERS
# -------------------------- 
def extract_json(text: str):
    """Extract JSON array from model output."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\[[\s\S]*\]", text, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON array found in model output.")
    return json.loads(m.group(0))

def normalize_dets(dets: Any, W: int, H: int) -> List[Dict[str, Any]]:
    """
    Always output pixel xyxy int boxes with key "bbox".
    Accepts:
    - bbox or bbox_2d
    - either pixel coords OR 0..1000 normalized (auto-detected)
    """
    if not isinstance(dets, list):
        raise ValueError(f"Detections must be a list, got {type(dets)}")
    
    tmp = []
    for item in dets:
        if not isinstance(item, dict):
            continue
        label = item.get("label", None)
        b = item.get("bbox", None)
        if b is None:
            b = item.get("bbox_2d", None)
        if label is None or b is None or not isinstance(b, list) or len(b) != 4:
            continue
        try:
            x1, y1, x2, y2 = map(float, b)
        except Exception:
            continue
        tmp.append({"bbox": [x1, y1, x2, y2], "label": str(label)})
    
    if not tmp:
        return []
    
    max_coord = max(max(t["bbox"]) for t in tmp)
    min_coord = min(min(t["bbox"]) for t in tmp)
    img_not_1000ish = (abs(W - 1000) > 80) or (abs(H - 1000) > 80)
    looks_1000_norm = (0 <= min_coord) and (max_coord <= 1000.5) and img_not_1000ish
    
    if looks_1000_norm:
        sx = W / 1000.0
        sy = H / 1000.0
        for t in tmp:
            x1, y1, x2, y2 = t["bbox"]
            t["bbox"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    
    out = []
    allowed = set([s.strip().lower() for s in LABEL_OPTIONS])
    for t in tmp:
        x1, y1, x2, y2 = t["bbox"]
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        # clamp
        x1 = max(0, min(x1, W - 1))
        x2 = max(0, min(x2, W - 1))
        y1 = max(0, min(y1, H - 1))
        y2 = max(0, min(y2, H - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        label = t["label"].strip().lower()
        if label not in allowed:
            continue
        out.append({"bbox": [x1, y1, x2, y2], "label": label})
    
    return out

def iter_images(image_dir: str, exts=(".jpg", ".jpeg", ".png", ".webp")):
    p = Path(image_dir)
    for fp in sorted(p.rglob("*")):
        if fp.suffix.lower() in exts:
            yield fp

def run_one_image(model: str, img_path: str) -> str:
    """Run model and return raw text response."""
    resp = chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a vision detection engine. "
                    "You MUST output ONLY valid JSON array. "
                    "No markdown, no explanation, no extra keys. "
                    "bbox order MUST be [x_min,y_min,x_max,y_max]. "
                    "bbox MUST be absolute pixel coordinates for the original image. "
                    "Use key name exactly: bbox."
                ),
            },
            {"role": "user", "content": PROMPT, "images": [img_path]},
        ],
    )
    return resp["message"]["content"]

def process_raw_response(raw: str, W: int, H: int) -> Tuple[List[Dict], Dict[str, str]]:
    """
    Process raw model output and return (detections, errors).
    Returns empty list + error dict if processing fails.
    """
    errors = {}
    
    # Try to extract JSON
    try:
        data = extract_json(raw)
    except Exception as e:
        errors["json_parse"] = repr(e)
        return [], errors
    
    # Try to normalize
    try:
        dets = normalize_dets(data, W, H)
    except Exception as e:
        errors["normalize"] = repr(e)
        return [], errors
    
    return dets, errors

# -------------------------- 
# MAIN
# -------------------------- 
def main():
    # Edit these:
    IMAGE_DIR = "data/data_new_yolo/valid/images"
    OUT_RAW_JSON = "pred_qwen3vl_ollama_raw.json"  # NEW: raw outputs
    OUT_CLEAN_JSON = "pred_qwen3vl_ollama_pixel_xyxy.json"  # cleaned outputs
    MODEL = "qwen3-vl:latest"
    
    print("[image dir]", os.path.abspath(IMAGE_DIR))
    paths = list(iter_images(IMAGE_DIR))
    print("[num images]", len(paths))
    
    if not paths:
        raise RuntimeError("No images found.")
    
    # Storage
    raw_outputs: Dict[str, Dict[str, Any]] = {}
    predictions: Dict[str, List[Dict[str, Any]]] = {}
    failures: Dict[str, str] = {}
    
    for fp in tqdm(paths, desc="Ollama detect"):
        img_abs = str(fp.resolve())
        filename = fp.name
        
        try:
            # Get image size
            with Image.open(img_abs) as im:
                W, H = im.size
            
            # Run model - ALWAYS save raw output
            raw = run_one_image(MODEL, img_abs)
            
            # Save raw output with metadata
            raw_outputs[filename] = {
                "raw_text": raw,
                "width": W,
                "height": H,
                "timestamp": time.time(),
            }
            
            # Try to process
            dets, errors = process_raw_response(raw, W, H)
            
            if errors:
                failures[filename] = json.dumps(errors)
                raw_outputs[filename]["processing_errors"] = errors
            
            predictions[filename] = dets
            
        except Exception as e:
            # Catastrophic failure (can't even run model)
            error_msg = repr(e)
            failures[filename] = error_msg
            predictions[filename] = []
            raw_outputs[filename] = {
                "raw_text": None,
                "error": error_msg,
                "timestamp": time.time(),
            }
    
    # Save RAW outputs
    raw_payload = {
        "meta": {
            "model": MODEL,
            "created_unix": int(time.time()),
            "total_images": len(paths),
        },
        "raw_outputs": raw_outputs,
    }
    
    with open(OUT_RAW_JSON, "w", encoding="utf-8") as f:
        json.dump(raw_payload, f, ensure_ascii=False, indent=2)
    
    print(f"[saved raw] {OUT_RAW_JSON}")
    
    # Save CLEANED outputs
    clean_payload = {
        "meta": {
            "model": MODEL,
            "bbox_format": "xyxy_pixel_int",
            "labels_lowercase": True,
            "created_unix": int(time.time()),
        },
        "predictions": predictions,
        "failures": failures,
    }
    
    with open(OUT_CLEAN_JSON, "w", encoding="utf-8") as f:
        json.dump(clean_payload, f, ensure_ascii=False, indent=2)
    
    print(f"[saved clean] {OUT_CLEAN_JSON}")
    
    # Summary
    print(f"[total images] {len(paths)}")
    print(f"[failures] {len(failures)}")
    print(f"[success] {len([p for p in predictions.values() if p])}")
    
    if failures:
        print("\nFirst 3 failures:")
        for fname, err in list(failures.items())[:3]:
            print(f"  {fname}: {err[:100]}")

if __name__ == "__main__":
    main()