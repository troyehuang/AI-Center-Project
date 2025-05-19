import os
import json
import certifi
# Force Python to use certifi's CA cert file
os.environ['SSL_CERT_FILE'] = certifi.where()


from google import genai
from PIL import Image

# Initialize the Gemini client
client = genai.Client(api_key="AIzaSyDEuCAdJcd4b-tKkX9PJX72vYcVXHcoMr4")

# Prompt: ask for JSON array of objects with bbox and label only,
# choosing label from a predefined set
LABEL_OPTIONS = [
    'PC', 'bathtub', 'bench', 'bike stand', 'bin', 'cabinet', 'ceiling light', 'column', 'couch', 'dishwasher', 'display', 'drier', 'elevator', 'fire extinguisher', 'grating', 'hanger', 'heating', 'inner door', 'inner window', 'kitchen', 'ladder', 'lamp', 'letterbox', 'mirror', 'outer door', 'outer wall', 'outlet', 'paper dispenser', 'partition', 'shelf', 'sign', 'sink', 'stairs', 'switch', 'urinal', 'whiteboard', 'window'
]
PROMPT = (
    f"Please detect all objects with bounding boxes in this image. "
    f"For each object, output only the bounding box coordinates and the true label of the object in valid JSON format. "
    f"The label must be chosen from the following list: {LABEL_OPTIONS}. "
    "The output should be a JSON array of objects, each with keys \"bbox\" and \"label\", "
    "where \"bbox\" is a list [x_min, y_min, x_max, y_max] and \"label\" is the chosen label."
)

# Directories and output
IMAGE_DIR = "C:/Users/User/Desktop/aic/AI-Center-Project/data_new_yolo/valid/images"
OUTPUT_JSON = "gemini_valid_detection_results.json"
ERROR_LOG = "processing_errors.log"


def load_existing_results(path):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_results(path, data):
    with open(path, "w", encoding="utf-8") as out_f:
        json.dump(data, out_f, ensure_ascii=False, indent=2)


def process_images():
    # Gather all .jpg files
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(".jpg")]
    total_images = len(image_files)

    # Load existing results to resume
    all_results = load_existing_results(OUTPUT_JSON)

    for idx, filename in enumerate(image_files, start=1):
        # Skip already processed
        if filename in all_results:
            print(f"Skipping {filename} ({idx}/{total_images}) - already processed")
            continue

        print(f"Processing {idx}/{total_images}: {filename}")
        img_path = os.path.join(IMAGE_DIR, filename)
        image = Image.open(img_path)

        # Call Gemini API
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[PROMPT, image]
        )

        text = response.text.strip()
        objects = []
        # Try parsing full text
        try:
            objects = json.loads(text)
        except json.JSONDecodeError:
            # Attempt to extract JSON array from text
            start = text.find('[')
            end = text.rfind(']') + 1
            if start != -1 and end != -1:
                snippet = text[start:end]
                try:
                    objects = json.loads(snippet)
                except json.JSONDecodeError:
                    pass
            # Log errors if still empty or not a list
            if not isinstance(objects, list):
                with open(ERROR_LOG, "a", encoding="utf-8") as elog:
                    elog.write(f"{filename}\n{text}\n---\n")
                objects = []

        # Store and save incrementally
        all_results[filename] = objects
        save_results(OUTPUT_JSON, all_results)

    print("Processing complete.")

if __name__ == "__main__":
    process_images()
