import streamlit as st
import pandas as pd
from io import BytesIO
from PIL import Image
from yolov12 import yolov12_inference
from rf_detr import rfdetr_inference
from smolvlm_ft import smolvlm_inference
import cv2
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter
import tempfile


MAX_WIDTH = 100
MAX_HEIGHT = 100

def filling_form(result_df, editable_rows):
    for idx, row in result_df.iterrows():
        cols = st.columns([2, 2, 2, 2, 2, 2, 2, 2])
        #cols[1].write(row['Class Label'])
        new_class_label = cols[1].text_area(f"Class_Label_{idx}", value=row["Class Label"], height=70, label_visibility="collapsed")
        #cols[2].write(row['EBKP Code'])
        new_ebkp_code = cols[2].text_area(f"EBKP_Code_{idx}", value=row["EBKP Code"], height=70, label_visibility="collapsed")
        cols[3].write(row['Confidence'])
        #cols[4].write(f"{int(row['Count of this Class in Image'])}")
        new_count = cols[4].text_area(f"Count_{idx}", value=int(row["Count of this Class in Image"]), height=70, label_visibility="collapsed")
        #cols[5].write(row['Description'])
        new_description = cols[5].text_area(f"Description_{idx}", value=row["Description"], height=70, label_visibility="collapsed")
        #cols[6].write(row['Material'])
        new_material = cols[6].text_area(f"Material_{idx}", value=row["Material"], height=70, label_visibility="collapsed")
        #cols[7].write(row['Condition'])
        new_condition = cols[7].text_area(f"Condition_{idx}", value=row["Condition"], height=70, label_visibility="collapsed")
        try:
            img = Image.open(row['Cropped Image'])
            cols[0].image(img, width=80)
        except Exception:
            cols[0].write("Image not found")
        
        # Store the modified row
        editable_rows.append({
            "Cropped Image": row["Cropped Image"],
            "Class Label": new_class_label,
            "EBKP Code": new_ebkp_code,
            "Confidence": row["Confidence"],
            "Count of this Class in Image": new_count,
            "Description": new_description,
            "Material": new_material,
            "Condition": new_condition
        })
    


st.title("Reused material detector")

st.text("This project aims to recognize materials, conditions, and joint types of existing building components for their reuse evaluation.")

# if "show_examples" not in st.session_state:
#     st.session_state.show_examples = False
# if st.button("Show/Hide examples"):
#     st.session_state.show_examples = not st.session_state.show_examples

# if st.session_state.show_examples:
#     st.subheader("Example Image output")
#     st.image("preprocessing/output_frames/frame_00000.jpg", width=500)
#     # Dummy result for demonstration
#     result_df = pd.DataFrame({
#         "Material": ["example1", "Metal", "Wood"],
#         "Confidence": [0.95, 0.89, 0.77],
#         "Image": [
#             "preprocessing/output_objects/frame_00000_obj_0.jpg",
#             "preprocessing/output_objects/frame_00000_obj_1.jpg",
#             "preprocessing/output_objects/frame_00000_obj_2.jpg",
#         ]
#     })
#     header_cols = st.columns([2, 2, 2])
#     header_cols[0].write("**Material**")
#     header_cols[1].write("**Confidence**")
#     header_cols[2].write("**Image**")
#     for _, row in result_df.iterrows():
#         cols = st.columns([2, 2, 2])
#         cols[0].write(row['Material'])
#         cols[1].write(f"{row['Confidence']:.2f}")
#         try:
#             img = Image.open(row['Image'])
#             cols[2].image(img, width=80)
#         except Exception:
#             cols[2].write("Image not found")
                
#     st.markdown("<hr style='margin:1rem 0;'>", unsafe_allow_html=True)

#     st.image("preprocessing/output_frames/frame_00005.jpg", width=500)
#     # Dummy result for demonstration
#     result_df = pd.DataFrame({
#         "Material": ["example1", "Metal", "Wood"],
#         "Confidence": [0.95, 0.89, 0.77],
#         "Image": [
#             "preprocessing/output_objects/frame_00000_obj_0.jpg",
#             "preprocessing/output_objects/frame_00000_obj_1.jpg",
#             "preprocessing/output_objects/frame_00000_obj_2.jpg",
#         ]
#     })
#     header_cols = st.columns([2, 2, 2])
#     header_cols[0].write("**Material**")
#     header_cols[1].write("**Confidence**")
#     header_cols[2].write("**Image**")
#     for _, row in result_df.iterrows():
#         cols = st.columns([2, 2, 2])
#         cols[0].write(row['Material'])
#         cols[1].write(f"{row['Confidence']:.2f}")
#         try:
#             img = Image.open(row['Image'])
#             cols[2].image(img, width=80)
#         except Exception:
#             cols[2].write("Image not found")


model_choice = st.selectbox(
    "Please select the object detection model you want to use:",
    ["YOLOv12", "RF-DETR"]
)

confidence_val = st.slider("You can filter low-quality detected objects by adjusting this value", min_value=0, max_value=100, value=80)


uploaded_file = st.file_uploader("You can upload the image or video here:", type=["jpg", "png", "mp4"])


if uploaded_file is not None:
    st.success(f"File uploaded: {uploaded_file.name}")

    # You can now read the uploaded_file as a byte stream or pass it to your model
    file_bytes = uploaded_file.read()
    # Pass it to your detection function TODO
    if model_choice == "YOLOv12":
        result_df, result_img = yolov12_inference(file_bytes, uploaded_file.name, confidence_val)
    elif model_choice == "RF-DETR":
        result_df, result_img = rfdetr_inference(file_bytes, uploaded_file.name, confidence_val)

    # Call VLM model for each cropped image
    #result_df = smolvlm_inference(result_df, uploaded_file.name)

    # Show result image
    st.subheader("Annotated Image")
    st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))

    # Show result as table
    st.subheader("Detected Building Components")
    edit_result = st.toggle("Enable/Disable edit mode for correcting the results", value=False)
    print("Edit result: ", edit_result)
    #st.text("Here is the output of the first few rows of the uploaded file:")
    header_cols = st.columns([2, 2, 2, 2, 2, 2, 2, 2])
    header_cols[0].write("**Cropped Image**")
    header_cols[1].write("**Class Label**")
    header_cols[2].write("**EBKP Code**")
    header_cols[3].write("**Confidence of object detection**")
    header_cols[4].write("**Count of this Class in Image**")
    header_cols[5].write("**Description**")
    header_cols[6].write("**Material**")
    header_cols[7].write("**Condition**")

    editable_rows = []
    if edit_result:
        with st.form("edit_form"):
            for idx, row in result_df.iterrows():
                cols = st.columns([2, 2, 2, 2, 2, 2, 2, 2])
                #cols[1].write(row['Class Label'])
                new_class_label = cols[1].text_area(f"Class_Label_{idx}", value=row["Class Label"], height=70, label_visibility="collapsed")
                #cols[2].write(row['EBKP Code'])
                new_ebkp_code = cols[2].text_area(f"EBKP_Code_{idx}", value=row["EBKP Code"], height=70, label_visibility="collapsed")
                cols[3].write(row['Confidence'])
                #cols[4].write(f"{int(row['Count of this Class in Image'])}")
                new_count = cols[4].text_area(f"Count_{idx}", value=int(row["Count of this Class in Image"]), height=70, label_visibility="collapsed")
                #cols[5].write(row['Description'])
                new_description = cols[5].text_area(f"Description_{idx}", value=row["Description"], height=70, label_visibility="collapsed")
                #cols[6].write(row['Material'])
                new_material = cols[6].text_area(f"Material_{idx}", value=row["Material"], height=70, label_visibility="collapsed")
                #cols[7].write(row['Condition'])
                new_condition = cols[7].text_area(f"Condition_{idx}", value=row["Condition"], height=70, label_visibility="collapsed")
                try:
                    img = Image.open(row['Cropped Image'])
                    cols[0].image(img, width=80)
                except Exception:
                    cols[0].write("Image not found")
                
                # Store the modified row
                editable_rows.append({
                    "Cropped Image": row["Cropped Image"],
                    "Class Label": new_class_label,
                    "EBKP Code": new_ebkp_code,
                    "Confidence": row["Confidence"],
                    "Count of this Class in Image": new_count,
                    "Description": new_description,
                    "Material": new_material,
                    "Condition": new_condition
                })
            submitted = st.form_submit_button("Submit Edits")
    else:
        for idx, row in result_df.iterrows():
            cols = st.columns([2, 2, 2, 2, 2, 2, 2, 2])
            cols[1].write(row['Class Label'])
            cols[2].write(row['EBKP Code'])
            cols[3].write(row['Confidence'])
            cols[4].write(f"{int(row['Count of this Class in Image'])}")
            cols[5].write(row['Description'])
            cols[6].write(row['Material'])
            cols[7].write(row['Condition'])
            try:
                img = Image.open(row['Cropped Image'])
                cols[0].image(img, width=80)
            except Exception:
                cols[0].write("Image not found")
            
            # Store the modified row
            editable_rows.append({
                "Cropped Image": row["Cropped Image"],
                "Class Label": row["Class Label"],
                "EBKP Code": row["EBKP Code"],
                "Confidence": row["Confidence"],
                "Count of this Class in Image": row["Count of this Class in Image"],
                "Description": row["Description"],
                "Material": row["Material"],
                "Condition": row["Condition"]
            })
    # result_df["Image"] = result_df["Image"].apply(lambda url: f'<img src="{url}" width="80"/>')
    # html_table = result_df.to_html(escape=False, index=False)
    # st.markdown(html_table, unsafe_allow_html=True)
    # st.dataframe(result_df)

    # Convert dataFrame to excel in-memory
    # output = BytesIO()
    # result_df.to_excel(output, index=False)
    # output.seek(0)
    #edited_df = pd.DataFrame(editable_rows)
    # --------------------------------------------------------

    # --------------------------------------------------------

    should_export = not edit_result or submitted
    # Set excel file for downloading
    if should_export:
        # Build DataFrame from session state
        edited_df = pd.DataFrame(editable_rows)
        # using openpyxl to create an excel file with images
        wb = Workbook()
        ws = wb.active
        ws.title = "Detections"
        for r_idx, row in enumerate(dataframe_to_rows(edited_df, index=False, header=True), start=1):
            ws.append(row)

            # Check if this is a data row (not header) and has a valid image path
            if r_idx > 1:  # Skip header row
                try:
                    img_path = row[0]  # Assumes 'Cropped Image' is the first column
                    img = XLImage(img_path)
                    # Open image with PIL to get original size
                    with Image.open(img_path) as pil_img:
                        orig_width, orig_height = pil_img.size

                    scale_w = MAX_WIDTH / orig_width
                    scale_h = MAX_HEIGHT / orig_height
                    scale = min(1.0, scale_w, scale_h)  # prevent upscaling

                    # Optionally scale
                    img.width = int(orig_width * scale)
                    img.height = int(orig_height * scale)

                    row_index = ws.max_row
                    img_cell = f"A{row_index}"
                    ws[img_cell].value = None
                    ws.add_image(img, img_cell)

                    # Set row height
                    ws.row_dimensions[row_index].height = img.height * 0.75  # Excel uses points

                    # Set column width
                    col_letter = get_column_letter(1)  # Column A
                    ws.column_dimensions[col_letter].width = img.width * 0.25
                except Exception as e:
                    print(f"Could not embed image for row {r_idx}: {e}")
        
        # Finalize and serve the Excel file
        output = BytesIO()
        wb.save(output)
        output.seek(0)
        st.download_button(
            label="Click here to download your updated Excel",
            data=output,
            file_name="result_with_edits.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
 