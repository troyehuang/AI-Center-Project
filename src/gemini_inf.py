import os
import cv2
import json
import certifi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict
from google import genai

# Secure connection
os.environ['SSL_CERT_FILE'] = certifi.where()
#client = genai.Client(api_key="AIzaSyBNKg0I1SJ1PiJwF83L_P77yxGjg6by6-U")
client = genai.Client(api_key="AIzaSyDEuCAdJcd4b-tKkX9PJX72vYcVXHcoMr4")

def try_parse_json_response(text):
    try:
        return json.loads(text)
    except:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end])
            except:
                return None
        return None


def gemini_desmate_inference(crop, label, crop_filename):
    # Gemini analysis
    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    material, description = "N/A", "N/A"
    error = None
    try:
        custom_prompt = (
            f"This is a cropped image of a '{label}'.\n"
            "Please return a JSON object with:\n"
            "- 'material': the main material this object is made of\n"
            "- 'description': a short description of the object and its use\n"
            "Only return valid JSON with the keys 'material' and 'description'."
        )

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[custom_prompt, pil_crop]
        )

        parsed = try_parse_json_response(response.text.strip())
        if isinstance(parsed, dict):
            material = parsed.get("material", "N/A")
            description = parsed.get("description", "N/A")
            return material, description, error
    except Exception as e:
        print(f"Gemini error on {crop_filename}: {e}")
        error = str(e)
        return "ERROR", "ERROR", error


def gemini_condition_inference(crop, crop_filename):
    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    condition = "N/A"
    error = None
    prompt = (
        "You are an expert product quality assessment system. Analyze the provided product image and strictly classify its condition into ONE of these categories:\n\n"
        "[CLASSIFICATION CATEGORIES]\n"
        "- Good: Minor surface wear, fully functional, no structural issues\n"
        "- Average: Visible scratches/dents, moderate wear, functional but with cosmetic flaws\n"
        "- Poor: Significant damage, structural issues, missing parts or non-functional\n\n"
        "[OUTPUT REQUIREMENTS]\n"
        "1. Output ONLY the single most appropriate category name in UPPERCASE\n"
        "2. No explanations or additional text\n\n"
        "Provide your classification:"
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[prompt, pil_crop]
        )
        result = response.text.strip().upper()
        if result in ["GOOD", "AVERAGE", "POOR"]:
            condition = result
        else:
            condition = "INVALID"
    except Exception as e:
        print(f"Gemini condition error on {crop_filename}: {e}")
        condition = "ERROR"
        error = str(e)
    return condition, error


def gemini_condition_with_examples(crop, crop_filename, example_data):
    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    condition = "N/A"
    error = None

    examples = ""
    contents = []
    prompt_header = """You are an expert product quality assessment system. Analyze the provided product image and strictly classify its condition into ONE of these categories:

    [CLASSIFICATION CATEGORIES]
    - Good: Minor surface wear, fully functional, no structural issues
    - Average: Visible scratches/dents, moderate wear, functional but with cosmetic flaws
    - Poor: Significant damage, structural issues, missing parts or non-functional

    [EXAMPLES]"""

    for idx, (img, label) in enumerate(example_data):
        examples += f"Example {label}: Image {idx+1} -> {label}\n"
        contents.append(img)

    full_prompt = f"{prompt_header}\n{examples}\n\n[OUTPUT REQUIREMENTS]\n1. Output ONLY the single most appropriate category name in UPPERCASE\n2. No explanations or additional text\n\nProvide your classification:"

    contents.insert(0, full_prompt)  # Prompt first
    contents.append(pil_crop)        # Query image last

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=contents
        )
        result = response.text.strip().upper()
        if result in ["GOOD", "AVERAGE", "POOR"]:
            condition = result
        else:
            condition = "INVALID"
    except Exception as e:
        print(f"Gemini few-shot error on {crop_filename}: {e}")
        error = str(e)
        condition = "ERROR"
    return condition, error
