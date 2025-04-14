import os
from google import genai
import PIL.Image
import time

client = genai.Client(api_key="")  


PROMPT = """Please detect all object with bounding box in this image (The label of bounding box is not 100% correct with the object in the bounding box, please give the true label of corresponding object in bounding box), and for each object with bounding box, please analyze the object and provide the following information in English, separated by commas:

A visual description of the object
The material type of the object
The condition of the object (choose from "As-new", "Good" or "Damaged")

Format your output as (txt format):
[Bounding Box], [Label], [Visual description], [Material type], [Condition], [Evidence]

Example output (txt format):
[120, 80, 300, 200], Steel Rebar, Bundle of rust-free metal rods with uniform texture, Metal, As-new, Factory-fresh appearance with protective coating intact.   
[214, 461, 508, 578], Door, Wooden door with glazing, Wooden, Good, The door is in good condition with no visible damage.
[450, 320, 600, 450], Concrete Slab, Gray rectangular slab with deep cracks, Concrete, Damaged, Visible fissures and crumbling edges suggest weathering or stress."""

IMAGE_DIR = "output_frames"
OUTPUT_FILE = "gemini_responses.txt"
ERROR_LOG = "processing_errors.log"

def process_images():
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(".jpg")]
    total_images = len(image_files)
    
    for idx, filename in enumerate(image_files, 1):
        
        progress = f"[{idx}/{total_images}]".ljust(10)
        percentage = f"{idx/total_images:.0%}".rjust(4)
        print(f"\r{progress} {percentage} | {filename}", end="")
        
        img_path = os.path.join(IMAGE_DIR, filename)
        image = PIL.Image.open(img_path)
        
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[PROMPT, image]
        )

        with open(OUTPUT_FILE, "a") as f:
            f.write(f"{filename}\n")
            f.write(f"{response.text.strip()}\n")


if __name__ == "__main__":
    process_images()