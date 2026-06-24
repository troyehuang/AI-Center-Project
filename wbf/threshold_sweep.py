"""
threshold_sweep.py — full-range WBF threshold sweep (real numbers, not hardcoded).

Reuses the same fusion methodology as run_pipeline.py (confidence floor 0.1
per detector, matching the actual deployed operating-point evaluation that
produced wbf_results_valid.json), then sweeps the final confidence
threshold tau across the FULL natural range instead of an arbitrary
hand-picked window, to confirm tau*=0.55 is really the F1-maximizing point
and not just the best value inside an arbitrarily chosen [0.25, 0.70] slice.

Natural bounds: with a per-detector floor of 0.1, a box seen by only one
detector has fused score in [0.05, 0.5]; a box seen by both has fused score
in [0.1, 1.0]. So tau below 0.05 keeps everything, and tau above 1.0 keeps
nothing -- the sweep below uses [0.05, 0.95] in steps of 0.025 to safely
bracket the entire region where the kept-set actually changes.

Usage:
  python threshold_sweep.py --split valid
"""
import os, json, yaml, warnings, argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np

warnings.filterwarnings("ignore")

HERE        = Path(__file__).parent
DATA_YAML   = HERE / "../data_new_yolo/data.yaml"
YOLO_CKPT   = HERE / "yolo_best.pt"
RFDETR_CKPT = HERE / "rfdetr_best.pth"

YOLO_CONF   = 0.1   # matches run_pipeline.py -- the script that produced
RFDETR_CONF = 0.1   # the reported tau*=0.55 operating-point numbers
WBF_IOU_THR = 0.5
EVAL_IOU    = 0.5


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
        res  = model(str(Path(img_dir) / fname), conf=YOLO_CONF, verbose=False)[0]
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
            pred = model.predict(img, threshold=RFDETR_CONF)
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
    """No threshold cut -- keep every fused box + its continuous score."""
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


def evaluate_at_thr(ensemble, gt, thr):
    TP = FP = FN = 0
    for stem in sorted(set(gt) | set(ensemble)):
        gt_boxes = gt.get(stem, [])
        pr_boxes = [(c, cf, x1, y1, x2, y2) for c, cf, x1, y1, x2, y2 in ensemble.get(stem, [])
                    if cf >= thr]
        matched = set()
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

    print(f"\nFull-range WBF threshold sweep | {split.upper()} | {len(image_files)} images")
    gt = load_gt(image_files, img_dir, lbl_dir)

    print("\n[1/3] YOLO inference (conf>=0.1)...")
    yolo_dets = run_yolo(image_files, img_dir)

    print("\n[2/3] RF-DETR inference (conf>=0.1)...")
    rfdetr_dets = run_rfdetr(image_files, img_dir, cat_map)

    print("\n[3/3] WBF fusion (no cut) + full threshold sweep...")
    ensemble_dets = apply_wbf_full(yolo_dets, rfdetr_dets, image_files, img_dir, n_classes)

    all_scores = sorted({round(sc, 4) for dets in ensemble_dets.values() for _, sc, *_ in dets})
    print(f"  fused score range observed: [{all_scores[0]:.4f}, {all_scores[-1]:.4f}]")

    thresholds = np.round(np.arange(0.05, 0.96, 0.025), 4).tolist()
    rows = []
    for t in thresholds:
        p, r, f1, tp, fp, fn = evaluate_at_thr(ensemble_dets, gt, t)
        rows.append({"tau": t, "prec": p, "rec": r, "f1": f1, "TP": tp, "FP": fp, "FN": fn})

    best = max(rows, key=lambda row: row["f1"])

    out = {"split": split, "sweep": rows, "best": best}
    out_file = HERE / f"wbf_threshold_sweep_{split}.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n  {'tau':>6} {'Prec':>7} {'Rec':>7} {'F1':>7} {'TP':>5} {'FP':>5} {'FN':>5}")
    for row in rows:
        flag = "  <-- best" if row is best else ""
        print(f"  {row['tau']:>6.3f} {row['prec']:>7.4f} {row['rec']:>7.4f} "
              f"{row['f1']:>7.4f} {row['TP']:>5} {row['FP']:>5} {row['FN']:>5}{flag}")

    print(f"\n  Global best: tau={best['tau']:.3f}  F1={best['f1']:.4f}")
    print(f"\n[saved] {out_file}")


if __name__ == "__main__":
    main()
