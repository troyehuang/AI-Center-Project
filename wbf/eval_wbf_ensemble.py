"""
eval_wbf_ensemble.py — WBF ensemble: YOLO-best + RF-DETR-best
Both fine-tuned on the same 37-class indoor building dataset.

Strategy:
  - Run both models at low confidence floor (0.1) to expose all candidates
  - WBF clusters overlapping same-class boxes across both models
  - Fused conf = sum(confs_in_cluster) / n_models
    -> both models agree at 0.5 each  => fused ~0.5  (kept)
    -> single model at 0.5, other absent => fused ~0.25 (kept at --wbf-thr 0.25)
    -> single model at 0.5, other absent => fused ~0.25 (dropped at --wbf-thr 0.30)
  Default --wbf-thr 0.25 preserves full YOLO baseline + adds RF-DETR unique discoveries

Usage:
  python eval_wbf_ensemble.py --split valid
  python eval_wbf_ensemble.py --split test
  python eval_wbf_ensemble.py --split valid --wbf-thr 0.30
"""

import os, json, yaml, warnings, argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np

warnings.filterwarnings("ignore")

DATA_YAML   = "data_new_yolo/data.yaml"
YOLO_CKPT   = "yolo_best.pt"
RFDETR_CKPT = "new_final_output_rfdetr_25/checkpoint_best_total.pth"

YOLO_CONF   = 0.1      # floor for YOLO (WBF decides final threshold)
RFDETR_CONF = 0.1      # floor for RF-DETR
WBF_IOU_THR = 0.5      # IoU threshold to cluster boxes in WBF
EVAL_IOU    = 0.5      # IoU for TP matching


def load_classes():
    with open(DATA_YAML) as f:
        return yaml.safe_load(f)["names"]


def build_rfdetr_to_yolo_map(coco_json_path, yolo_names):
    """Map RF-DETR category_id → YOLO 0-indexed class id via name matching."""
    with open(coco_json_path) as f:
        coco = json.load(f)
    name2yolo = {n.strip().lower(): i for i, n in enumerate(yolo_names)}
    mapping = {}
    for cat in coco["categories"]:
        name = cat["name"].strip().lower()
        if name in name2yolo:
            mapping[cat["id"]] = name2yolo[name]
    return mapping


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
    """
    WBF for one class. Input boxes pixel xyxy, returns pixel xyxy + fused scores.
    fused_conf = sum(confs_in_cluster) / n_total_models
    """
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

    # greedy clustering: each unassigned box seeds a new cluster,
    # then absorbs all overlapping unassigned boxes (vs. cluster seed)
    assigned = np.zeros(len(all_boxes), dtype=bool)
    clusters = []
    for i in range(len(all_boxes)):
        if assigned[i]:
            continue
        cluster = [i]
        assigned[i] = True
        for j in range(i+1, len(all_boxes)):
            if not assigned[j]:
                if box_iou(all_boxes[i], all_boxes[j]) >= iou_thr:
                    cluster.append(j)
                    assigned[j] = True
        clusters.append(cluster)

    out_boxes, out_scores = [], []
    for c in clusters:
        cb = all_boxes[c]
        cs = all_scores[c]
        w  = cs / cs.sum()
        fused_box   = (w[:, None] * cb).sum(axis=0)
        fused_score = cs.sum() / n_models
        out_boxes.append([
            fused_box[0]*img_w, fused_box[1]*img_h,
            fused_box[2]*img_w, fused_box[3]*img_h,
        ])
        out_scores.append(fused_score)
    return out_boxes, out_scores


def run_yolo(image_files, img_dir):
    from ultralytics import YOLO
    model = YOLO(YOLO_CKPT)
    dets = {}
    for fname in tqdm(image_files, desc="YOLO  "):
        stem = Path(fname).stem
        res  = model(str(Path(img_dir) / fname), conf=YOLO_CONF, verbose=False)[0]
        dets[stem] = [
            (int(b.cls.item()), float(b.conf.item()), *b.xyxy[0].tolist())
            for b in res.boxes
        ]
    return dets


def run_rfdetr(image_files, img_dir, cat_map):
    from rfdetr import RFDETRBase
    model = RFDETRBase(pretrain_weights=RFDETR_CKPT)
    dets  = {}
    for fname in tqdm(image_files, desc="RFDETR"):
        stem = Path(fname).stem
        img  = Image.open(Path(img_dir) / fname).convert("RGB")
        try:
            pred = model.predict(img, threshold=RFDETR_CONF)
        except Exception:
            dets[stem] = []
            continue
        items = []
        if pred is not None and len(pred) > 0:
            confs = (pred.confidence
                     if pred.confidence is not None
                     else np.ones(len(pred.xyxy)))
            for box, cls_id, conf in zip(pred.xyxy, pred.class_id, confs):
                yolo_cls = cat_map.get(int(cls_id))
                if yolo_cls is not None:
                    items.append((yolo_cls, float(conf),
                                  float(box[0]), float(box[1]),
                                  float(box[2]), float(box[3])))
        dets[stem] = items
    return dets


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
                    s = box_iou((x1, y1, x2, y2), (gx1, gy1, gx2, gy2))
                    if s > best_iou:
                        best_iou, best_j = s, j
            if best_iou >= EVAL_IOU:
                TP += 1; matched.add(best_j)
            else:
                FP += 1
        FN += sum(1 for j in range(len(gt_boxes)) if j not in matched)
    prec = TP/(TP+FP) if (TP+FP) else 0.0
    rec  = TP/(TP+FN) if (TP+FN) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    return prec, rec, f1, TP, FP, FN


def apply_wbf(yolo_dets, rfdetr_dets, image_files, img_dir, n_classes, wbf_thr):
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
            y_confs = [cf                for c,cf,x1,y1,x2,y2 in y_all if c == cls_id]
            r_boxes = [[x1,y1,x2,y2] for c,cf,x1,y1,x2,y2 in r_all if c == cls_id]
            r_confs = [cf                for c,cf,x1,y1,x2,y2 in r_all if c == cls_id]

            if not y_boxes and not r_boxes:
                continue

            fused_boxes, fused_scores = wbf_single_class(
                y_boxes, y_confs, r_boxes, r_confs, W, H, WBF_IOU_THR)

            for box, sc in zip(fused_boxes, fused_scores):
                if sc >= wbf_thr:
                    final.append((cls_id, sc, *box))

        ensemble[stem] = final
    return ensemble


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",   default="valid", choices=["valid", "test"])
    parser.add_argument("--wbf-thr", type=float, default=0.25,
                        help="Minimum fused confidence to keep a box (default 0.25). "
                             "0.25 = preserve full YOLO baseline + RF-DETR unique "
                             "discoveries. 0.35+ = more aggressive FP suppression.")
    args = parser.parse_args()

    split    = args.split
    wbf_thr  = args.wbf_thr
    img_dir  = f"data_new_yolo/{split}/images"
    lbl_dir  = f"data_new_yolo/{split}/labels"
    coco_ann = f"data_new_coco/{split}/_annotations.coco.json"

    yolo_names = load_classes()
    cat_map    = build_rfdetr_to_yolo_map(coco_ann, yolo_names)
    n_classes  = len(yolo_names)

    image_files = sorted(f for f in os.listdir(img_dir)
                         if f.lower().endswith((".jpg", ".png", ".jpeg")))

    LINE = 72
    print(f"\n{'='*LINE}")
    print(f"  WBF Ensemble (YOLO + RF-DETR)  |  {split.upper()} SET  |  "
          f"{len(image_files)} images")
    print(f"  YOLO_CONF={YOLO_CONF}  RFDETR_CONF={RFDETR_CONF}  "
          f"WBF_IOU={WBF_IOU_THR}  WBF_FINAL_THR={wbf_thr}")
    print(f"{'='*LINE}")

    gt = load_gt(image_files, img_dir, lbl_dir)

    print("\n[1/4] YOLO inference...")
    yolo_dets = run_yolo(image_files, img_dir)

    print("\n[2/4] RF-DETR inference...")
    rfdetr_dets = run_rfdetr(image_files, img_dir, cat_map)

    # Individual baselines at conf=0.5
    yolo_base = {stem: [(c,cf,x1,y1,x2,y2) for c,cf,x1,y1,x2,y2 in dets if cf >= 0.5]
                 for stem, dets in yolo_dets.items()}
    rfdetr_base = {stem: [(c,cf,x1,y1,x2,y2) for c,cf,x1,y1,x2,y2 in dets if cf >= 0.5]
                   for stem, dets in rfdetr_dets.items()}

    b_prec, b_rec, b_f1, b_tp, b_fp, b_fn = evaluate(yolo_base,   gt)
    r_prec, r_rec, r_f1, r_tp, r_fp, r_fn = evaluate(rfdetr_base, gt)

    print("\n[3/4] Applying WBF...")
    ensemble_dets = apply_wbf(yolo_dets, rfdetr_dets, image_files,
                               img_dir, n_classes, wbf_thr)

    e_prec, e_rec, e_f1, e_tp, e_fp, e_fn = evaluate(ensemble_dets, gt)

    # Count unique per-model boxes
    total_y = sum(len(v) for v in yolo_dets.values())
    total_r = sum(len(v) for v in rfdetr_dets.values())
    total_e = sum(len(v) for v in ensemble_dets.values())

    out = {
        "split": split, "wbf_thr": wbf_thr,
        "yolo_baseline":   {"prec": b_prec, "rec": b_rec, "f1": b_f1,
                            "TP": b_tp, "FP": b_fp, "FN": b_fn},
        "rfdetr_baseline": {"prec": r_prec, "rec": r_rec, "f1": r_f1,
                            "TP": r_tp, "FP": r_fp, "FN": r_fn},
        "wbf_ensemble":    {"prec": e_prec, "rec": e_rec, "f1": e_f1,
                            "TP": e_tp, "FP": e_fp, "FN": e_fn},
        "dF1_vs_yolo":   e_f1 - b_f1,
        "dF1_vs_rfdetr": e_f1 - r_f1,
    }
    out_file = f"wbf_ensemble_results_{split}.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    de_y = e_f1 - b_f1; sign_y = "+" if de_y >= 0 else ""
    de_r = e_f1 - r_f1; sign_r = "+" if de_r >= 0 else ""

    print(f"\n{'='*LINE}")
    print(f"  {'Method':<34} {'Prec':>7} {'Rec':>7} {'F1':>7} "
          f"{'TP':>5} {'FP':>5} {'FN':>5}")
    print(f"  {'-'*65}")
    print(f"  {'YOLO baseline (conf>=0.5)':<34} {b_prec:>7.4f} {b_rec:>7.4f} "
          f"{b_f1:>7.4f} {b_tp:>5} {b_fp:>5} {b_fn:>5}")
    print(f"  {'RF-DETR baseline (conf>=0.5)':<34} {r_prec:>7.4f} {r_rec:>7.4f} "
          f"{r_f1:>7.4f} {r_tp:>5} {r_fp:>5} {r_fn:>5}")
    print(f"  {'WBF Ensemble (thr={:.2f})'.format(wbf_thr):<34} {e_prec:>7.4f} "
          f"{e_rec:>7.4f} {e_f1:>7.4f} {e_tp:>5} {e_fp:>5} {e_fn:>5}  "
          f"dF1={sign_y}{de_y:.4f} vs YOLO")
    print(f"{'='*LINE}")
    print(f"\n  Input box counts: YOLO={total_y}  RF-DETR={total_r}  "
          f"after WBF+thr={total_e}")
    print(f"\n[saved] {out_file}")


if __name__ == "__main__":
    main()
