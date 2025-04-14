from ultralytics import YOLO
import cv2
import os
import json

# Load the model
model = YOLO("finetune_with_freeze/finetune_with_freeze2/weights/best.pt")

# Set up paths
video_path = "videos/HXE_B1_no_columns_241205.mp4"   # CHANGE video here
output_dir = "output_frames"
os.makedirs(output_dir, exist_ok=True)

bbox_json_path = os.path.join(output_dir, "bboxes.json")
bboxes_dict = {}

# Open video
cap = cv2.VideoCapture(video_path)
frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 inference on the frame
    results = model(frame)

    # Plot bounding boxes and save image
    annotated_frame = results[0].plot()
    frame_filename = os.path.join(output_dir, f"frame_{frame_id:05d}.jpg")
    cv2.imwrite(frame_filename, annotated_frame)

    # Collect bbox data
    frame_key = f"frame_{frame_id:05d}"
    bboxes_dict[frame_key] = []

    for box in results[0].boxes:
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bboxes_dict[frame_key].append({
            "class": cls,
            "confidence": conf,
            "bbox": [x1, y1, x2, y2]
        })

    frame_id += 1

cap.release()

# Save the bboxes dictionary as JSON
with open(bbox_json_path, 'w') as f:
    json.dump(bboxes_dict, f, indent=4)

print(f"Annotated frames saved to '{output_dir}', bounding boxes saved to '{bbox_json_path}'")
