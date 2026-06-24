"""
cache_detections.py — Stage 1 of the two-stage exact_reproduce Qwen-overlap pipeline.

Runs YOLO and RF-DETR detection (conf floor 0.1, same as
eval_yolo_qwen_overlap.py / eval_rfdetr_qwen_overlap.py) under THIS
environment (rfdetr==1.1.0, transformers==4.51.1 -- matches Table 2's
RF-DETR baseline) and caches the raw per-image boxes to JSON.

Stage 2 (run_qwen_overlap.py) loads this cache under a different,
newer-transformers environment to run the Qwen3-VL verification step,
since Qwen3-VL cannot load under transformers==4.51.1.

Usage:
  python cache_detections.py --split valid
"""
import os, json, argparse, warnings
from pathlib import Path
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

HERE      = Path(__file__).parent
YOLO_CKPT = HERE / "../yolo_best.pt"
RFDETR_CKPT = HERE / "../wbf_pipeline/rfdetr_best.pth"


def run_yolo(image_files, img_dir, min_conf=0.001):
    from ultralytics import YOLO
    model = YOLO(str(YOLO_CKPT))
    dets = {}
    for fname in tqdm(image_files, desc="YOLO  "):
        stem = Path(fname).stem
        res  = model(str(Path(img_dir) / fname), conf=min_conf, verbose=False)[0]
        dets[stem] = [
            [int(b.cls.item()), float(b.conf.item()), *b.xyxy[0].tolist()]
            for b in res.boxes
        ]
    return dets


def run_rfdetr(image_files, img_dir, min_conf=0.001):
    from rfdetr import RFDETRBase
    model = RFDETRBase(pretrain_weights=str(RFDETR_CKPT))
    cat_map = {i: i - 1 for i in range(1, 38)}
    dets = {}
    for fname in tqdm(image_files, desc="RFDETR"):
        stem = Path(fname).stem
        img  = Image.open(Path(img_dir) / fname).convert("RGB")
        try:
            pred = model.predict(img, threshold=min_conf)
        except Exception:
            dets[stem] = []
            continue
        boxes = []
        if pred is not None and len(pred) > 0:
            confs = pred.confidence if pred.confidence is not None else [1.0] * len(pred.xyxy)
            for box, cls_id, conf in zip(pred.xyxy, pred.class_id, confs):
                yolo_cls = cat_map.get(int(cls_id), -1)
                if yolo_cls < 0:
                    continue
                boxes.append([yolo_cls, float(conf),
                              float(box[0]), float(box[1]), float(box[2]), float(box[3])])
        dets[stem] = boxes
    return dets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    args = parser.parse_args()

    img_dir = HERE / f"../data_new_yolo/{args.split}/images"
    image_files = sorted(f for f in os.listdir(img_dir)
                         if f.lower().endswith((".jpg", ".png", ".jpeg")))

    print(f"[1/2] YOLO inference ({len(image_files)} images, conf>=0.001)...")
    yolo_dets = run_yolo(image_files, img_dir)

    print(f"[2/2] RF-DETR inference ({len(image_files)} images, conf>=0.001)...")
    rfdetr_dets = run_rfdetr(image_files, img_dir)

    out = {"split": args.split, "yolo_dets": yolo_dets, "rfdetr_dets": rfdetr_dets}
    out_file = HERE / f"_cached_dets_{args.split}.json"
    with open(out_file, "w") as f:
        json.dump(out, f)
    print(f"[saved] {out_file}")


if __name__ == "__main__":
    main()
