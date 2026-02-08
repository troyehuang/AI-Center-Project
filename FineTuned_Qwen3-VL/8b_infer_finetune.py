import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel


# =========================
# CONFIG
# =========================
BASE_MODEL   = "Qwen/Qwen3-VL-8B-Instruct"
ADAPTER_DIR  = Path("ft_8b_outputs/qwen3vl_qlora_coco_1000/lora_adapter")

VAL_COCO     = Path("data/data_new_coco/valid/_annotations.coco.json")
VAL_IMG_DIR  = VAL_COCO.parent

OUT_JSON     = Path("8b_pred_qwen3vl_ft_pixel_xyxy.json")

MAX_IMAGES     = None          # None = all
MAX_NEW_TOKENS = 4096          # increase if needed
USE_4BIT       = True          # QLoRA adapter -> usually True
MAX_DETS_CAP   = 300           # hard cap to avoid insane repetition outputs
DEDUP          = True          # remove exact duplicates


# =========================
# Prompt must match training
# =========================
def build_prompt(allowed_labels: List[str]) -> str:
    return (
        "Detect all objects with bounding boxes.\n"
        f"Allowed labels: {allowed_labels}\n"
        "Return ONLY valid JSON array. No markdown. No explanation. No extra text.\n"
        'Format: [{"bbox":[x_min,y_min,x_max,y_max],"label":"..."}]\n'
        "Rules:\n"
        "- bbox are integers in 0..1000 coordinate space\n"
        "- bbox order is [x_min,y_min,x_max,y_max]\n"
        "- label must be exactly one of Allowed labels\n"
        f"- return at most {MAX_DETS_CAP} detections\n"
        "- do not repeat identical boxes\n"
    )


# =========================
# Helpers
# =========================
def load_coco(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def clamp_int(v: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(v)), hi))

def denorm_1000_to_pixels(b: List[float], W: int, H: int) -> List[float]:
    x1, y1, x2, y2 = map(float, b)
    return [x1 / 1000.0 * W, y1 / 1000.0 * H, x2 / 1000.0 * W, y2 / 1000.0 * H]

def _strip_to_assistant(text: str) -> str:
    if "assistant" in text:
        text = text.rsplit("assistant", 1)[1]
    text = text.strip()
    # remove code fences if any
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    return text

def extract_first_balanced_json_array(text: str) -> Any:
    """
    Robustly extract the first JSON array from text by bracket-balancing.
    Works even if there is other junk around, and avoids greedy regex issues.
    """
    text = _strip_to_assistant(text)

    # find first '['
    start = text.find("[")
    if start == -1:
        raise ValueError("No '[' found for JSON array.")

    depth = 0
    end = None
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end is None:
        raise ValueError("JSON array not closed (truncated output).")

    chunk = text[start:end]
    return json.loads(chunk)

def clean_to_pixel_xyxy(
    dets: Any, W: int, H: int, allowed_set: set,
    max_cap: int = MAX_DETS_CAP, dedup: bool = DEDUP
) -> List[Dict[str, Any]]:
    if not isinstance(dets, list):
        return []

    out: List[Dict[str, Any]] = []
    seen = set()

    for d in dets:
        if len(out) >= max_cap:
            break
        if not isinstance(d, dict):
            continue

        label = str(d.get("label", "")).strip().lower()

        b = d.get("bbox", None)
        if b is None:
            b = d.get("bbox_2d", None)
        if not (isinstance(b, list) and len(b) == 4):
            continue

        if label not in allowed_set:
            continue

        x1, y1, x2, y2 = denorm_1000_to_pixels(b, W, H)
        x1 = clamp_int(x1, 0, W - 1)
        x2 = clamp_int(x2, 0, W - 1)
        y1 = clamp_int(y1, 0, H - 1)
        y2 = clamp_int(y2, 0, H - 1)
        if x2 <= x1 or y2 <= y1:
            continue

        key = (label, x1, y1, x2, y2)
        if dedup and key in seen:
            continue
        seen.add(key)

        out.append({"label": label, "bbox": [x1, y1, x2, y2]})

    return out


def main():
    coco = load_coco(VAL_COCO)

    img_id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}
    cat_id_to_name = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}
    allowed_labels = sorted(set(cat_id_to_name.values()))
    allowed_set = set(allowed_labels)
    prompt = build_prompt(allowed_labels)

    try:
        processor = AutoProcessor.from_pretrained(ADAPTER_DIR)
    except Exception:
        processor = AutoProcessor.from_pretrained(BASE_MODEL)

    quant_cfg = None
    if USE_4BIT:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )

    base = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        quantization_config=quant_cfg,
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    img_ids = sorted(img_id_to_file.keys())
    if MAX_IMAGES is not None:
        img_ids = img_ids[:MAX_IMAGES]

    predictions: Dict[str, List[Dict[str, Any]]] = {}
    failures: Dict[str, str] = {}
    raw_outputs: Dict[str, str] = {}

    for img_id in tqdm(img_ids, desc="Infer"):
        fn = img_id_to_file[img_id]
        img_path = VAL_IMG_DIR / fn

        if not img_path.exists():
            predictions[fn] = []
            failures[fn] = "missing_image"
            raw_outputs[fn] = ""
            continue

        try:
            im = Image.open(img_path).convert("RGB")
            W, H = im.size

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": prompt},
                ],
            }]

            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )

            # Move tensors only (safer with device_map="auto")
            for k, v in list(inputs.items()):
                if torch.is_tensor(v):
                    inputs[k] = v.to(base.device)

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )

            text = processor.tokenizer.decode(out_ids[0], skip_special_tokens=True)
            raw_outputs[fn] = text  # full raw

            arr = extract_first_balanced_json_array(text)
            dets = clean_to_pixel_xyxy(arr, W, H, allowed_set)
            predictions[fn] = dets

        except Exception as e:
            predictions[fn] = []
            failures[fn] = repr(e)
            raw_outputs[fn] = raw_outputs.get(fn, "")

    payload = {
        "meta": {
            "base_model": BASE_MODEL,
            "adapter_dir": str(ADAPTER_DIR),
            "bbox_format": "xyxy_pixel_int",
            "created_unix": int(time.time()),
            "max_images": MAX_IMAGES,
            "max_new_tokens": MAX_NEW_TOKENS,
            "use_4bit": USE_4BIT,
            "max_dets_cap": MAX_DETS_CAP,
            "dedup": DEDUP,
        },
        "predictions": predictions,
        "failures": failures,
        "raw_outputs": raw_outputs,
    }

    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    total = len(predictions)
    nonempty = sum(1 for v in predictions.values() if isinstance(v, list) and len(v) > 0)
    total_boxes = sum(len(v) for v in predictions.values() if isinstance(v, list))
    print(f"\n[saved] {OUT_JSON}")
    print(f"[stats] images={total} nonempty_images={nonempty} total_boxes={total_boxes} failures={len(failures)}")

    if failures:
        print("\nFirst 5 failures:")
        for k, v in list(failures.items())[:5]:
            print(" ", k, "=>", v)


if __name__ == "__main__":
    main()
