import streamlit as st
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
import tempfile
import pandas as pd
from openpyxl import load_workbook
from PIL import Image
from io import BytesIO
import tempfile
import os

def extract_images_and_conditions(uploaded_file):
    # Save uploaded file to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    wb = load_workbook(tmp_path)
    ws = wb.active

    # Map row index to image
    image_map = {}
    for img in ws._images:
        try:
            row = img.anchor._from.row + 1  # Excel rows are 1-based
            image_map[row] = img
        except:
            continue

    results = []

    # Iterate over actual rows (starting from 2 to skip header)
    for idx, row in enumerate(ws.iter_rows(min_row=2, max_col=2), start=2):
        condition = row[1].value
        img_obj = image_map.get(idx)

        if img_obj:
            img_bytes = img_obj._data()
            pil_img = Image.open(BytesIO(img_bytes))
            results.append((pil_img, condition))

    os.unlink(tmp_path)
    return results


# # Streamlit part
# st.title("Excel Image and Condition Reader")

# uploaded_file = st.file_uploader("Upload Excel file with embedded images", type=["xlsx"])

# if uploaded_file:
#     try:
#         extracted_data = extract_images_and_conditions(uploaded_file)
#         print(f"Extracted {len(extracted_data)} images and conditions.")

#         for idx, (img, condition) in enumerate(extracted_data):
#             st.image(img, caption=f"Condition: {condition}", use_column_width=True)

#             # You can call your processing function here
#             # process_image_and_condition(img, condition)

#     except Exception as e:
#         st.error(f"Error reading file: {e}")
