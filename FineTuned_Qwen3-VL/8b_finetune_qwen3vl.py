import json, random
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
from torch.utils.data import Dataset
from PIL import Image

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# =========================
# CONFIG
# =========================
BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

TRAIN_COCO = Path("data/data_new_coco/train/_annotations.coco.json")
VAL_COCO   = Path("data/data_new_coco/valid/_annotations.coco.json")

TRAIN_IMG_DIR = TRAIN_COCO.parent
VAL_IMG_DIR   = VAL_COCO.parent

OUT_DIR = Path("ft_8b_outputs/qwen3vl_qlora_coco_1000")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_TRAIN_SAMPLES = None   # set e.g. 200 for quick test
MAX_VAL_SAMPLES   = None

# training knobs
EPOCHS = 1
LR = 2e-4
BATCH = 1
GRAD_ACCUM = 8


# =========================
# 1000 normalization utils
# =========================
def xywh_to_xyxy(x, y, w, h):
    return [x, y, x + w, y + h]

def xyxy_pixels_to_1000(xyxy, W, H):
    x1, y1, x2, y2 = xyxy
    return [
        x1 / W * 1000.0,
        y1 / H * 1000.0,
        x2 / W * 1000.0,
        y2 / H * 1000.0,
    ]

def clamp01k(v: float) -> int:
    return max(0, min(1000, int(round(v))))

def clean_dets_1000(dets: List[Dict[str, Any]], allowed_set: set) -> List[Dict[str, Any]]:
    out = []
    for d in dets:
        lab = d["label"].strip().lower()
        if lab not in allowed_set:
            continue
        x1, y1, x2, y2 = d["bbox"]
        x1 = clamp01k(x1); y1 = clamp01k(y1); x2 = clamp01k(x2); y2 = clamp01k(y2)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({"bbox": [x1, y1, x2, y2], "label": lab})
    return out


# =========================
# COCO loaders
# =========================
def load_coco(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def coco_maps(coco: Dict[str, Any]):
    img_id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}
    cat_id_to_name = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}
    ann_by_img = {}
    for ann in coco["annotations"]:
        ann_by_img.setdefault(ann["image_id"], []).append(ann)
    return img_id_to_file, cat_id_to_name, ann_by_img


# =========================
# Prompt (must match inference)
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
    )


# =========================
# Dataset (SFT)
# =========================
class COCOSFTDataset(Dataset):
    def __init__(
        self,
        coco_json: Path,
        img_dir: Path,
        processor: AutoProcessor,
        allowed_labels: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
    ):
        self.processor = processor
        self.coco = load_coco(coco_json)
        self.img_dir = img_dir
        self.img_id_to_file, self.cat_id_to_name, self.ann_by_img = coco_maps(self.coco)

        all_labels = sorted(set(self.cat_id_to_name.values()))
        self.allowed_labels = all_labels if allowed_labels is None else [x.strip().lower() for x in allowed_labels]
        self.allowed_set = set(self.allowed_labels)
        self.prompt = build_prompt(self.allowed_labels)

        ids = sorted(self.img_id_to_file.keys())
        samples = []
        for img_id in ids:
            fn = self.img_id_to_file[img_id]
            p = self.img_dir / fn
            if p.exists():
                samples.append((img_id, fn, p))
        if max_samples is not None:
            samples = samples[:max_samples]
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_id, fn, img_path = self.samples[idx]
        im = Image.open(img_path).convert("RGB")
        W, H = im.size

        anns = self.ann_by_img.get(img_id, [])
        dets = []
        for ann in anns:
            label = self.cat_id_to_name.get(ann["category_id"], "").strip().lower()
            x, y, w, h = ann["bbox"]
            xyxy = xywh_to_xyxy(x, y, w, h)
            b1000 = xyxy_pixels_to_1000(xyxy, W, H)
            dets.append({"bbox": b1000, "label": label})

        dets = clean_dets_1000(dets, self.allowed_set)
        answer = json.dumps(dets, ensure_ascii=False)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": self.prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            },
        ]
        return {"messages": messages}


# =========================
# Collator
# =========================
class QwenVLCollator:
    def __init__(self, processor: AutoProcessor):
        self.processor = processor

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        messages_list = [ex["messages"] for ex in batch]
        inputs = self.processor.apply_chat_template(
            messages_list,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )

        labels = inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100
        inputs["labels"] = labels
        return inputs


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for 8B. Use a GPU.")

    processor = AutoProcessor.from_pretrained(BASE_MODEL)

    # --- QLoRA 4-bit ---
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # IMPORTANT:
    # - DO NOT use device_map="auto" in this training setup.
    # - Force everything to cuda:0 to avoid meta/offload gradient mismatch.
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
    )

    # trainer stability
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = COCOSFTDataset(TRAIN_COCO, TRAIN_IMG_DIR, processor, None, MAX_TRAIN_SAMPLES)
    val_ds   = COCOSFTDataset(VAL_COCO,   VAL_IMG_DIR,   processor, None, MAX_VAL_SAMPLES)
    collator = QwenVLCollator(processor)

    args = TrainingArguments(
        output_dir=str(OUT_DIR),
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        warmup_steps=50,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        bf16=True,
        fp16=False,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer.train()

    save_dir = OUT_DIR / "lora_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    processor.save_pretrained(str(save_dir))
    print(f"\n[saved adapter] {save_dir}")


if __name__ == "__main__":
    main()
