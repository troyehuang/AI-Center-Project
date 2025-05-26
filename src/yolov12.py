import os
import cv2
import numpy as np
import pandas as pd
from collections import defaultdict
from ultralytics import YOLO
import matplotlib.pyplot as plt
from IPython.display import display, HTML
import torch


from smolvlm_ft import smolvlm_inference
from gemini_inf import gemini_desmate_inference, gemini_condition_inference, gemini_condition_with_examples

# Load model 
model = YOLO("best_checkpoint_yolov12m/best.pt")

# Mapping class names with EBKP codes
label_to_ebkp = {
    "PC": "J02.03",
    "bathtub": "D08.05",
    "bench": "I06.02",
    "bike stand": "I06.02",
    "bin": "I06.04",
    "cabinet": "G05.01",
    "ceiling light": "D01.05",
    "column": "C03.02",
    "couch": "J01.01",
    "dishwasher": "H03.05",
    "display": "J01.01",
    "drier": "H04.05",
    "elevator": "D12.01",
    "fire extinguisher": "D04.05",
    "grating": "I02.07",
    "hanger": "G05.01",
    "heating": "D05.05",
    "inner door": "G01.05",
    "inner window": "G01.04",
    "kitchen": "G05.02",
    "ladder": "I02.04",
    "lamp": "D01.05",
    "letterbox": "I06.02",
    "mirror": "G03.02",
    "outer door": "E03.02",
    "outer wall": "C02.01",
    "outlet": "D01.04",
    "paper dispenser": "H04.05",
    "partition": "G01.01",
    "shelf": "G05.01",
    "sign": "J01.04",
    "sink": "D08.05",
    "stairs": "C04.02",
    "switch": "D02.06",
    "urinal": "D09.05",
    "whiteboard": "J01.01",
    "window": "E03.01",
}


def yolov12_inference(uploaded_file, file_name, confidence_val, vlm_model, extracted_data=None):

    file_bytes = np.asarray(bytearray(uploaded_file), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    original_image = image.copy()

    # image_index = 0  # Change this to select a different image
    # image_path = os.path.join(test_dir, image_files[image_index])
    # image_name = os.path.splitext(os.path.basename(image_path))[0]

    # Create output folder
    output_crop_dir = f"cropped_detections/{file_name}"
    os.makedirs(output_crop_dir, exist_ok=True)

    # Run YOLO detection
    results = model(image, verbose=False)
    r = results[0]
    annotated_image = original_image.copy()
    boxes = r.boxes

    print("Number of object detected: ", len(boxes))
    
    # Count total instances per class
    table_data = []
    class_totals = defaultdict(int)
    if boxes is not None:
        # clses = boxes.cls.cpu().numpy()
        # for cls in clses:
        #     label = r.names[int(cls)]
        #     class_totals[label] += 1
            
        for idx, (xyxy, conf, cls) in enumerate(zip(boxes.xyxy.cpu().numpy(),
                                                    boxes.conf.cpu().numpy(),
                                                    boxes.cls.cpu().numpy())):
            confidence = float(conf)
            if confidence < confidence_val / 100:
                continue  # Skip low-confidence detections

            label = r.names[int(cls)]
            class_totals[label] += 1  # Count only confident detections

            x1, y1, x2, y2 = map(int, xyxy)

            # Crop from original image
            crop = original_image[y1:y2, x1:x2]
            crop_filename = f"{label}_{idx+1}_conf{confidence:.2f}.jpg"
            crop_path = os.path.join(output_crop_dir, crop_filename)
            cv2.imwrite(crop_path, crop)

            # Draw on annotated image
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_image, f"{label} {confidence:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # Call VLM model for each cropped image
            # Condition classification
            error_info = None
            if vlm_model == "SmolVLM":
                cond_pre = smolvlm_inference(crop_path)
            elif vlm_model == "GEMINI":
                cond_pre, error = gemini_condition_inference(crop, crop_filename)
            else:
                cond_pre, error = gemini_condition_with_examples(crop, crop_filename, extracted_data)
            #cond_pre = "GOOD"
            
            # Gemini analysis for material and description
            material, description, error = gemini_desmate_inference(crop, label, crop_filename)
            #material, description = "N/A", "N/A"
            
            if material == "ERROR" or description == "ERROR" or cond_pre == "ERROR":
                error_info = error

            table_data.append({
                "Cropped Image": crop_path,
                "Class Label": label,
                "EBKP Code": label_to_ebkp.get(label, "Unknown"),
                "Confidence": f"{confidence:.2f}",
                "Count of this Class in Image": class_totals[label],
                "Description": description,
                "Material": material.capitalize(),
                "Condition": cond_pre.replace(".", "")
            })


    df = pd.DataFrame(table_data)
    return df, annotated_image, error_info