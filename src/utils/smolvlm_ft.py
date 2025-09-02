import os
import pandas as pd
from PIL import Image
import torch
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load model and processor
model_id = "Shunchang/SmolVLM-Instruct-condition"
processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-Instruct")
# Load config and force attention type
from transformers import AutoConfig

config = AutoConfig.from_pretrained("HuggingFaceTB/SmolVLM-Instruct")
config.attn_implementation = "eager"

# Load model with modified config
model = Idefics3ForConditionalGeneration.from_pretrained(
    "HuggingFaceTB/SmolVLM-Instruct",
    config=config,
    torch_dtype=torch.bfloat16,
).to(DEVICE)

# Freeze vision encoder if desired
for param in model.model.vision_model.parameters():
    param.requires_grad = False

# Prompt from your original setup
PROMPT = r"""Analyze the provided product image and strictly classify its condition into ONE of these categories:

[CLASSIFICATION CATEGORIES]
- Good: Minor surface wear, fully functional, no structural issues
- Average: Visible scratches/dents, moderate wear, functional but with cosmetic flaws
- Poor: Significant damage, structural issues, missing parts or non-functional

[OUTPUT REQUIREMENTS]
1. Output ONLY the single most appropriate category name in UPPERCASE
2. No explanations or additional text

Provide your classification:"""


def smolvlm_inference(crop_path):

    # Local image to evaluate
    img = Image.open(crop_path).convert("RGB")
    
    # Build chat messages with image placeholder
    messages = [
        {
        "role": "user",
        "content": [
            {"type": "text", "text": "Answer briefly."},
            {"type": "text", "text": PROMPT},
            {"type": "image"}
        ]
    },
    ]

    # Prepare input with generation prompt
    txt = processor.apply_chat_template(messages, add_generation_prompt=True)
    batch = processor(text=txt, images=[img], return_tensors="pt", padding=True).to(DEVICE)
    # batch = {k: v.to(model.device) for k, v in batch.items()}

    # Generate prediction
    generated_ids = model.generate(**batch, max_new_tokens=5)
    # Trim the generated ids to remove the input ids
    trimmed_generated_ids = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(batch.input_ids, generated_ids)]
    pred = processor.batch_decode(trimmed_generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip().upper()
    
    return pred