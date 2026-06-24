"""
compute_wbf_map.py — mAP@0.5 and mAP@0.5:0.95 for the WBF ensemble,
computed with the same standardized ranked-list, 101-point-interpolation
AP implementation used for the Table 2 YOLO/RF-DETR baselines
(see ../eval_pipeline_poc.py: compute_map_at_iou / compute_map50_95).

Unlike run_pipeline.py / eval_wbf_ensemble.py (which apply a hard
confidence cutoff at --wbf-thr before evaluating P/R/F1 at one operating
point), this script keeps ALL fused boxes (no threshold cut) so the full
precision-recall curve can be swept — exactly mirroring how YOLO/RF-DETR
mAP was computed for Table 2.

Usage:
  python compute_wbf_map.py --split valid
"""
import os, json, yaml, warnings, argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import defaultdict
import numpy as np

warnings.filterwarnings("ignore")

HERE        = Path(__file__).parent
DATA_YAML   = HERE / "../data_new_yolo/data.yaml"
YOLO_CKPT   = HERE / "yolo_best.pt"
RFDETR_CKPT = HERE / "rfdetr_best.pth"

MIN_CONF    = 0.001   # matches eval_pipeline_poc.py's mAP methodology
WBF_IOU_THR = 0.5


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
                c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                x1 = (cx - w/2)*W;  y1 = (cy - h/2)*H
                x2 = (cx + w/2)*W;  y2 = (cy + h/2)*H
                boxes.append((c, x1, y1, x2, y2))
        gt[stem] = boxes
    return gt


def box_iou(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def wbf_single_class(yolo_boxes, yolo_scores, rfdetr_boxes, rfdetr_scores,
                     img_w, img_h, iou_thr=0.5):
    n_models = 2
    all_boxes, all_scores = [], []
    for box, sc in zip(yolo_boxes, yolo_scores):
        all_boxes.append([box[0]/img_w, box[1]/img_h, box[2]/img_w, box[3]/img_h])
        all_scores.append(float(sc))
    for box, sc in zip(rfdetr_boxes, rfdetr_scores):
        all_boxes.append([box[0]/img_w, box[1]/img_h, box[2]/img_w, box[3]/img_h])
        all_scores.append(float(sc))
    if not all_boxes:
        return [], []
    all_boxes  = np.array(all_boxes,  dtype=np.float32)
    all_scores = np.array(all_scores, dtype=np.float32)
    order = np.argsort(-all_scores)
    all_boxes  = all_boxes[order]
    all_scores = all_scores[order]
    assigned = np.zeros(len(all_boxes), dtype=bool)
    clusters = []
    for i in range(len(all_boxes)):
        if assigned[i]:
            continue
        cluster = [i]; assigned[i] = True
        for j in range(i+1, len(all_boxes)):
            if not assigned[j] and box_iou(all_boxes[i], all_boxes[j]) >= iou_thr:
                cluster.append(j); assigned[j] = True
        clusters.append(cluster)
    out_boxes, out_scores = [], []
    for c in clusters:
        cb = all_boxes[c]; cs = all_scores[c]
        w  = cs / cs.sum()
        fused_box   = (w[:, None] * cb).sum(axis=0)
        fused_score = cs.sum() / n_models
        out_boxes.append([fused_box[0]*img_w, fused_box[1]*img_h,
                          fused_box[2]*img_w, fused_box[3]*img_h])
        out_scores.append(fused_score)
    return out_boxes, out_scores


def run_yolo(image_files, img_dir):
    from ultralytics import YOLO
    model = YOLO(str(YOLO_CKPT))
    dets = {}
    for fname in tqdm(image_files, desc="YOLO  "):
        stem = Path(fname).stem
        res  = model(str(Path(img_dir) / fname), conf=MIN_CONF, verbose=False)[0]
        dets[stem] = [(int(b.cls.item()), float(b.conf.item()), *b.xyxy[0].tolist())
                      for b in res.boxes]
    return dets


def run_rfdetr(image_files, img_dir, cat_map):
    from rfdetr import RFDETRBase
    model = RFDETRBase(pretrain_weights=str(RFDETR_CKPT))
    dets  = {}
    for fname in tqdm(image_files, desc="RFDETR"):
        stem = Path(fname).stem
        img  = Image.open(Path(img_dir) / fname).convert("RGB")
        try:
            pred = model.predict(img, threshold=MIN_CONF)
        except Exception:
            dets[stem] = []; continue
        items = []
        if pred is not None and len(pred) > 0:
            confs = pred.confidence if pred.confidence is not None else np.ones(len(pred.xyxy))
            for box, cls_id, conf in zip(pred.xyxy, pred.class_id, confs):
                yolo_cls = cat_map.get(int(cls_id), -1)
                if yolo_cls >= 0:
                    items.append((yolo_cls, float(conf),
                                  float(box[0]), float(box[1]),
                                  float(box[2]), float(box[3])))
        dets[stem] = items
    return dets


def apply_wbf_full(yolo_dets, rfdetr_dets, image_files, img_dir, n_classes):
    """No threshold cut -- keep every fused box so the full PR curve can be swept."""
    ensemble = {}
    for fname in tqdm(image_files, desc="WBF   "):
        stem = Path(fname).stem
        img  = Image.open(Path(img_dir) / fname)
        W, H = img.size
        y_all = yolo_dets.get(stem, [])
        r_all = rfdetr_dets.get(stem, [])
        final = []
        for cls_id in range(n_classes):
            y_boxes = [[x1,y1,x2,y2] for c,cf,x1,y1,x2,y2 in y_all if c == cls_id]
            y_confs = [cf               for c,cf,x1,y1,x2,y2 in y_all if c == cls_id]
            r_boxes = [[x1,y1,x2,y2] for c,cf,x1,y1,x2,y2 in r_all if c == cls_id]
            r_confs = [cf               for c,cf,x1,y1,x2,y2 in r_all if c == cls_id]
            if not y_boxes and not r_boxes:
                continue
            fused_boxes, fused_scores = wbf_single_class(
                y_boxes, y_confs, r_boxes, r_confs, W, H, WBF_IOU_THR)
            for box, sc in zip(fused_boxes, fused_scores):
                final.append((cls_id, sc, *box))
        ensemble[stem] = final
    return ensemble


def compute_map_at_iou(preds, gt, num_classes, iou_thresh=0.5):
    """Identical methodology to eval_pipeline_poc.py::compute_map_at_iou."""
    class_preds = defaultdict(list)
    for stem, dets in preds.items():
        for cls, conf, x1, y1, x2, y2 in dets:
            class_preds[cls].append((conf, stem, (x1, y1, x2, y2)))
    per_ap = {}
    for cls in range(num_classes):
        n_gt = sum(1 for boxes in gt.values() for (c, *_) in boxes if c == cls)
        if n_gt == 0:
            continue
        sorted_preds = sorted(class_preds[cls], key=lambda x: -x[0])
        matched = defaultdict(set)
        tp = np.zeros(len(sorted_preds))
        fp = np.zeros(len(sorted_preds))
        for i, (conf, stem, pred_box) in enumerate(sorted_preds):
            candidates = [(j, (x1, y1, x2, y2))
                          for j, (c, x1, y1, x2, y2) in enumerate(gt.get(stem, []))
                          if c == cls and j not in matched[stem]]
            best_iou, best_j = 0.0, -1
            for j, gt_box in candidates:
                s = box_iou(pred_box, gt_box)
                if s > best_iou:
                    best_iou, best_j = s, j
            if best_iou >= iou_thresh:
                tp[i] = 1
                matched[stem].add(best_j)
            else:
                fp[i] = 1
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec  = cum_tp / (n_gt + 1e-9)
        prec = cum_tp / (cum_tp + cum_fp + 1e-9)
        ap = 0.0
        for t in np.linspace(0, 1, 101):
            p = prec[rec >= t].max() if (rec >= t).any() else 0.0
            ap += p / 101
        per_ap[cls] = ap
    map_val = float(np.mean(list(per_ap.values()))) if per_ap else 0.0
    return map_val, per_ap


def compute_map50_95(preds, gt, num_classes):
    thresholds = np.linspace(0.5, 0.95, 10)
    aps = [compute_map_at_iou(preds, gt, num_classes, iou_thresh=t)[0]
           for t in thresholds]
    return float(np.mean(aps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    args = parser.parse_args()
    split   = args.split
    img_dir = HERE / f"../data_new_yolo/{split}/images"
    lbl_dir = HERE / f"../data_new_yolo/{split}/labels"

    yolo_names = load_classes()
    cat_map    = {i: i - 1 for i in range(1, 38)}
    n_classes  = len(yolo_names)

    image_files = sorted(f for f in os.listdir(img_dir)
                         if f.lower().endswith((".jpg", ".png", ".jpeg")))

    print(f"\nComputing WBF mAP@0.5 / mAP@0.5:0.95 | {split.upper()} | {len(image_files)} images")
    gt = load_gt(image_files, img_dir, lbl_dir)

    print("\n[1/3] YOLO inference (conf>=0.001)...")
    yolo_dets = run_yolo(image_files, img_dir)

    print("\n[2/3] RF-DETR inference (conf>=0.001)...")
    rfdetr_dets = run_rfdetr(image_files, img_dir, cat_map)

    print("\n[3/3] WBF fusion (no threshold cut) + mAP sweep...")
    ensemble_dets = apply_wbf_full(yolo_dets, rfdetr_dets, image_files, img_dir, n_classes)

    wbf_map50, _ = compute_map_at_iou(ensemble_dets, gt, n_classes, iou_thresh=0.5)
    wbf_map50_95 = compute_map50_95(ensemble_dets, gt, n_classes)

    out = {"split": split, "wbf_map50": wbf_map50, "wbf_map50_95": wbf_map50_95}
    out_file = HERE / f"wbf_map_results_{split}.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n  WBF mAP@0.5      = {wbf_map50:.4f}")
    print(f"  WBF mAP@0.5:0.95 = {wbf_map50_95:.4f}")
    print(f"\n[saved] {out_file}")


if __name__ == "__main__":
    main()
