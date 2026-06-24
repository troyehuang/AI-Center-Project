"""
run_qwen_overlap.py — Stage 2 of the two-stage exact_reproduce Qwen-overlap pipeline.

Loads the YOLO/RF-DETR detections cached by cache_detections.py (computed under
rfdetr==1.1.0 / transformers==4.51.1, the environment that reproduces Table 2's
RF-DETR baseline), then runs the same overlap-gated Qwen3-VL verification cascade
as yolo_qwen_new/eval_yolo_qwen_overlap.py and eval_rfdetr_qwen_overlap.py -- but
under THIS (newer-transformers) environment, since Qwen3-VL cannot load under
transformers==4.51.1.

Usage:
  python run_qwen_overlap.py --split valid
"""
import os, json, argparse, warnings
import yaml
from pathlib import Path
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

HERE        = Path(__file__).parent
DATA_YAML   = HERE / "../data_new_yolo/data.yaml"
QWEN_MODEL_ID   = "Qwen/Qwen3-VL-8B-Instruct"
CONF_THRESH     = 0.5
CONF_FLOOR      = 0.1
IOU_THRESH      = 0.5
OVERLAP_THRESH  = 0.5

DAPT_PROMPT = (
    "Focus only on the object's shape, structure, and function — "
    "ignore the background, lighting, and room environment (DAPmt principle).\n\n"
    "The detector proposed '{label}' with {conf:.0%} confidence for this crop.\n"
    "Known building object classes: {classes}\n\n"
    "RULES — follow strictly:\n"
    "- confidence='high' ONLY when you can clearly identify the object and are >85%% certain.\n"
    "- confidence='medium' if you can see an object but are 60-85%% sure.\n"
    "- confidence='low' for any doubt: blurry crop, small object, partial occlusion, ambiguity.\n"
    "- If the crop shows background, wall, floor, ceiling, or nothing identifiable -> "
    "class='unknown', confidence='low'.\n"
    "- A wrong label is far worse than unknown — when in doubt, use 'low'.\n\n"
    'Return ONLY valid JSON: {{"class": "<name or unknown>", "confidence": "<high|medium|low>"}}'
)


def load_classes():
    with open(DATA_YAML) as f:
        return yaml.safe_load(f)["names"]


def load_gt(image_files, img_dir, lbl_dir):
    gt = {}
    for fname in image_files:
        stem = Path(fname).stem
        lbl  = Path(lbl_dir) / (stem + ".txt")
        img  = Image.open(Path(img_dir) / fname)
        W, H = img.size
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                x1 = (cx - w/2)*W;  y1 = (cy - h/2)*H
                x2 = (cx + w/2)*W;  y2 = (cy + h/2)*H
                boxes.append((cls, x1, y1, x2, y2))
        gt[stem] = boxes
    return gt


def box_iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    union = a1 + a2 - inter
    return inter/union if union > 0 else 0.0


def evaluate(preds, gt):
    TP = FP = FN = 0
    for stem in sorted(set(gt) | set(preds)):
        gt_boxes = gt.get(stem, [])
        pr_boxes = preds.get(stem, [])
        matched  = set()
        for cls, conf, x1, y1, x2, y2 in pr_boxes:
            best_iou, best_j = 0.0, -1
            for j, (gc, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                if gc == cls and j not in matched:
                    s = box_iou((x1,y1,x2,y2), (gx1,gy1,gx2,gy2))
                    if s > best_iou:
                        best_iou, best_j = s, j
            if best_iou >= IOU_THRESH:
                TP += 1; matched.add(best_j)
            else:
                FP += 1
        FN += sum(1 for j in range(len(gt_boxes)) if j not in matched)
    prec = TP/(TP+FP) if (TP+FP) else 0.0
    rec  = TP/(TP+FN) if (TP+FN) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    return prec, rec, f1, TP, FP, FN


def load_qwen():
    import torch
    from transformers import BitsAndBytesConfig, AutoProcessor, AutoModelForImageTextToText
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_MODEL_ID, quantization_config=bnb, device_map="cuda")
    proc = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
    return model, proc


def qwen_ask(model, proc, crop_pil, det_label, conf, known_classes):
    import torch
    prompt = DAPT_PROMPT.format(label=det_label, conf=conf, classes=known_classes)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": crop_pil},
        {"type": "text",  "text":  prompt},
    ]}]
    text   = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[crop_pil], return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    generated = proc.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    try:
        import json as _json
        start, end = generated.find("{"), generated.rfind("}") + 1
        data       = _json.loads(generated[start:end])
        label      = data.get("class", "unknown").strip()
        conf_level = data.get("confidence", "low").strip().lower()
        cls_id     = known_classes.index(label) if label in known_classes else None
        return cls_id, conf_level
    except Exception:
        return None, "low"


def run_pipeline(det_all, image_files, img_dir, known_classes, qwen_model, qwen_proc):
    stats = {"auto_kept": 0, "overlap_dropped": 0, "qwen_sent": 0,
             "qwen_kept": 0, "qwen_dropped": 0, "floor_dropped": 0}
    pipe_dets = {}
    for fname in tqdm(image_files, desc="Pipeline"):
        stem = Path(fname).stem
        img  = Image.open(Path(img_dir) / fname).convert("RGB")
        W, H = img.size
        dets = det_all.get(stem, [])

        accepted = [(c, cf, x1, y1, x2, y2) for c, cf, x1, y1, x2, y2 in dets if cf >= CONF_THRESH]
        final = list(accepted)
        stats["auto_kept"] += len(accepted)

        for cls_id, conf, x1, y1, x2, y2 in dets:
            if conf >= CONF_THRESH:
                continue
            if conf < CONF_FLOOR:
                stats["floor_dropped"] += 1
                continue

            max_overlap = max(
                (box_iou((x1, y1, x2, y2), (ax1, ay1, ax2, ay2))
                 for _, _, ax1, ay1, ax2, ay2 in accepted),
                default=0.0,
            )
            if max_overlap >= OVERLAP_THRESH:
                stats["overlap_dropped"] += 1
                continue

            cx1 = max(0, int(x1)); cy1 = max(0, int(y1))
            cx2 = min(W, int(x2)); cy2 = min(H, int(y2))
            if cx2 <= cx1 or cy2 <= cy1:
                stats["qwen_dropped"] += 1
                continue
            crop      = img.crop((cx1, cy1, cx2, cy2))
            det_label = known_classes[int(cls_id)] if int(cls_id) < len(known_classes) else "unknown"
            stats["qwen_sent"] += 1
            new_cls, conf_level = qwen_ask(qwen_model, qwen_proc, crop,
                                           det_label, conf, known_classes)
            if conf_level == "high" and new_cls is not None:
                final.append((new_cls, conf, x1, y1, x2, y2))
                stats["qwen_kept"] += 1
            else:
                stats["qwen_dropped"] += 1
        pipe_dets[stem] = final
    return pipe_dets, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    args = parser.parse_args()

    img_dir = HERE / f"../data_new_yolo/{args.split}/images"
    lbl_dir = HERE / f"../data_new_yolo/{args.split}/labels"

    known_classes = load_classes()
    image_files   = sorted(f for f in os.listdir(img_dir)
                           if f.lower().endswith((".jpg", ".png", ".jpeg")))
    gt = load_gt(image_files, img_dir, lbl_dir)

    cache_file = HERE / f"_cached_dets_{args.split}.json"
    with open(cache_file) as f:
        cache = json.load(f)
    yolo_all   = cache["yolo_dets"]
    rfdetr_all = cache["rfdetr_dets"]

    print("\nLoading Qwen3-VL-8B (4-bit NF4)...")
    qwen_model, qwen_proc = load_qwen()

    for name, det_all in (("yolo", yolo_all), ("rfdetr", rfdetr_all)):
        print(f"\n=== {name.upper()} + Qwen overlap-gated ===")
        baseline_dets = {
            stem: [(c, cf, x1, y1, x2, y2) for c, cf, x1, y1, x2, y2 in dets if cf >= CONF_THRESH]
            for stem, dets in det_all.items()
        }
        b_prec, b_rec, b_f1, b_tp, b_fp, b_fn = evaluate(baseline_dets, gt)

        pipe_dets, stats = run_pipeline(det_all, image_files, img_dir, known_classes,
                                        qwen_model, qwen_proc)
        p_prec, p_rec, p_f1, p_tp, p_fp, p_fn = evaluate(pipe_dets, gt)

        out = {
            "split": args.split,
            f"{name}_baseline": {"precision": b_prec, "recall": b_rec, "f1": b_f1,
                                 "TP": b_tp, "FP": b_fp, "FN": b_fn},
            f"{name}_qwen_overlap": {"precision": p_prec, "recall": p_rec, "f1": p_f1,
                                     "TP": p_tp, "FP": p_fp, "FN": p_fn},
            "routing_stats": stats,
            "dF1": p_f1 - b_f1,
        }
        out_file = HERE / f"{name}_qwen_overlap_results_{args.split}.json"
        with open(out_file, "w") as f:
            json.dump(out, f, indent=2)

        print(f"  baseline:     P={b_prec:.4f} R={b_rec:.4f} F1={b_f1:.4f}  TP={b_tp} FP={b_fp} FN={b_fn}")
        print(f"  qwen-overlap: P={p_prec:.4f} R={p_rec:.4f} F1={p_f1:.4f}  TP={p_tp} FP={p_fp} FN={p_fn}")
        print(f"  dF1 = {p_f1 - b_f1:+.4f}")
        print(f"  [saved] {out_file}")


if __name__ == "__main__":
    main()
