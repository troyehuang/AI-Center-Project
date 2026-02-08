# eval_coco_from_predjson.py
import os, json
import numpy as np
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

def compute_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = max(0, (box1[2] - box1[0])) * max(0, (box1[3] - box1[1]))
    area2 = max(0, (box2[2] - box2[0])) * max(0, (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def load_coco_gt(gt_path):
    with open(gt_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    image_id_to_filename = {img["id"]: img["file_name"] for img in coco["images"]}
    category_id_to_label = {cat["id"]: cat["name"].strip().lower() for cat in coco["categories"]}

    gt = defaultdict(lambda: {"boxes": [], "classes": []})
    for ann in coco["annotations"]:
        filename = image_id_to_filename[ann["image_id"]]
        label = category_id_to_label[ann["category_id"]]
        x, y, w, h = ann["bbox"]  # COCO is xywh pixels
        gt[filename]["boxes"].append([x, y, x + w, y + h])
        gt[filename]["classes"].append(label)

    return dict(gt)

def load_predictions(pred_json_path):
    with open(pred_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # supports either {"predictions": {...}} or direct dict
    preds = data.get("predictions", data)

    pred_dict = {}
    for filename, entries in preds.items():
        pred_dict[filename] = {"boxes": [], "classes": []}
        if not isinstance(entries, list):
            continue
        for det in entries:
            if not isinstance(det, dict):
                continue
            label = str(det.get("label", "")).strip().lower()
            b = det.get("bbox", None)
            if not (isinstance(b, list) and len(b) == 4):
                continue
            x1, y1, x2, y2 = map(float, b)
            pred_dict[filename]["boxes"].append([x1, y1, x2, y2])
            pred_dict[filename]["classes"].append(label)

    return pred_dict

def evaluate(gt_dict, pred_dict, iou_thresh=0.5):
    TP = FP = FN = 0

    # per-class
    cls_TP = defaultdict(int)
    cls_FP = defaultdict(int)
    cls_FN = defaultdict(int)

    all_filenames = sorted(set(gt_dict.keys()) | set(pred_dict.keys()))

    for filename in tqdm(all_filenames, desc=f"Eval IoU@{iou_thresh:.2f}"):
        gt_boxes = gt_dict.get(filename, {}).get("boxes", [])
        gt_classes = gt_dict.get(filename, {}).get("classes", [])
        pr_boxes = pred_dict.get(filename, {}).get("boxes", [])
        pr_classes = pred_dict.get(filename, {}).get("classes", [])

        matched_gt = set()

        for p_box, p_cls in zip(pr_boxes, pr_classes):
            best_iou = 0.0
            best_gt_idx = -1

            for i, (g_box, g_cls) in enumerate(zip(gt_boxes, gt_classes)):
                if i in matched_gt:
                    continue
                if p_cls != g_cls:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i

            if best_iou >= iou_thresh:
                TP += 1
                cls_TP[p_cls] += 1
                matched_gt.add(best_gt_idx)
            else:
                FP += 1
                cls_FP[p_cls] += 1

        # any unmatched gt is FN (count per gt class)
        for i, g_cls in enumerate(gt_classes):
            if i not in matched_gt:
                FN += 1
                cls_FN[g_cls] += 1

    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    per_class = {}
    all_classes = sorted(set(list(cls_TP.keys()) + list(cls_FP.keys()) + list(cls_FN.keys())))
    for c in all_classes:
        p = cls_TP[c] / (cls_TP[c] + cls_FP[c]) if (cls_TP[c] + cls_FP[c]) else 0.0
        r = cls_TP[c] / (cls_TP[c] + cls_FN[c]) if (cls_TP[c] + cls_FN[c]) else 0.0
        per_class[c] = {"TP": cls_TP[c], "FP": cls_FP[c], "FN": cls_FN[c], "precision": p, "recall": r}

    return {
        "iou_thresh": iou_thresh,
        "TP": TP, "FP": FP, "FN": FN,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class": per_class,
    }

def main():
    # edit these:
    GT_COCO_JSON = "data/data_new_coco/valid/_annotations.coco.json"
    PRED_JSON    = "pred_qwen3vl_ollama_pixel_xyxy.json"

    gt = load_coco_gt(GT_COCO_JSON)
    pred = load_predictions(PRED_JSON)

    # single threshold
    result_50 = evaluate(gt, pred, iou_thresh=0.5)
    print(json.dumps({k: v for k, v in result_50.items() if k != "per_class"}, indent=2))
    print("\nTop 15 classes by GT FN (misses):")
    misses = sorted(result_50["per_class"].items(), key=lambda kv: kv[1]["FN"], reverse=True)[:15]
    for c, stats in misses:
        print(c, stats)

    # optional: sweep thresholds (gives you a curve-like view)
    thresholds = np.linspace(0.5, 0.95, 10)
    sweep = []
    for t in thresholds:
        r = evaluate(gt, pred, iou_thresh=float(t))
        sweep.append({"iou": float(t), "precision": r["precision"], "recall": r["recall"], "f1": r["f1"]})

    out = {
        "single_iou_0.5": result_50,
        "sweep": sweep,
    }
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[saved] eval_results.json")

if __name__ == "__main__":
    main()
