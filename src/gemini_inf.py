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
client = genai.Client(api_key="AIzaSyBNKg0I1SJ1PiJwF83L_P77yxGjg6by6-U")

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


def gemini_inference(crop, label, crop_filename):
    # Gemini analysis
    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    material, description = "N/A", "N/A"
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
            return material, description
    except Exception as e:
        print(f"Gemini error on {crop_filename}: {e}")