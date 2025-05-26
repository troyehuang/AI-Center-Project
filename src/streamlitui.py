import streamlit as st
import pandas as pd
from io import BytesIO
from PIL import Image
from yolov12 import yolov12_inference
from rf_detr import rfdetr_inference
from smolvlm_ft import smolvlm_inference
from extract_table import extract_images_and_conditions
import cv2
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter
import tempfile
import os
import shutil
import torch
import time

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
    

torch.cuda.empty_cache()
torch.cuda.ipc_collect()
  
st.set_page_config(layout="wide")
            
st.title("Reused material detector")

st.text("This project aims to recognize materials, conditions, and joint types of existing building components for their reuse evaluation.")


objdet_model_choice = st.selectbox(
    "Please select the object detection model you want to use:",
    ["YOLOv12", "RF-DETR"]
)

vlm_model_choice = st.selectbox(
    "Please select the VLM model you want to use:",
    ["GEMINI","SmolVLM"]
)

if vlm_model_choice == "GEMINI":
    use_demos = st.radio(
    "Would you like to include demonstration examples to further guide the VLM in describing the condition?",
    ["Yes", "No"],
    index=1
)

confidence_val = st.slider("You can filter low-quality detected objects by adjusting this value", min_value=0, max_value=100, value=80)


uploaded_file = st.file_uploader("You can upload the image or video here:", type=["jpg", "png", "mp4"])

if vlm_model_choice == "GEMINI" and use_demos == "Yes":
    demostration_file = st.file_uploader("Please upload the Excel file for the demonstration. The first column contains an image of the object and the second column contains information about its condition: GOOD, AVERAGE or POOR)", type=["xlsx", "xls"])

if (vlm_model_choice == "GEMINI with demonstration" and uploaded_file is not None and demostration_file is not None) or (vlm_model_choice != "GEMINI with demonstration" and uploaded_file is not None):
    
    st.success(f"File uploaded: {uploaded_file.name}")
    uploadedfile_name = uploaded_file.name.lower()
    frame_images_bytes = []
    
    # Processing the uploaded file if its a video --------------------------------------------------------
    if uploadedfile_name.endswith(".mp4"):
        # Save to a temp file
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps

        st.subheader("Video Preview")
        st.video(tfile.name)
        st.write(f"Video duration: {duration:.2f} seconds, {total_frames} frames at {fps:.2f} FPS")

        # Let user choose the frequency of frame extraction
        video_interval = st.slider("Choose how frequently to extract frames (e.g., every 10th frame)", min_value=0, max_value=int(total_frames/10), value=int(total_frames/100))
        extractframes_status_placeholder = st.empty()
        
        if st.button("Proceed to extract frames"):
            st.session_state.extracting_frames = True
            extractframes_status_placeholder.success("Extracting frames...")
            frame_count = 0
            saved_count = 0
            # extracted_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % video_interval == 0:
                    os.makedirs("extracted_frames", exist_ok=True)
                    # Save the frame as an image
                    video_name = os.path.splitext(uploaded_file.name)[0] 
                    img_name = f"{video_name}_{frame_count}.jpg"
                    # extracted_frames.append(img_name)
                    #st.image(frame, caption=f"Frame {frame_count}", channels="BGR")
                    cv2.imwrite(os.path.join(f"extracted_frames/", img_name), frame)
                    saved_count += 1
                frame_count += 1

            extractframes_status_placeholder.success(f"Extracted {saved_count} frames")
    
    
            extracted_folder = "extracted_frames"
            if os.path.exists(extracted_folder):
                for filename in sorted(os.listdir(extracted_folder)):
                    if filename.lower().endswith((".jpg")):
                        file_path = os.path.join(extracted_folder, filename)
                        try:
                            # Open image and convert to bytes
                            with Image.open(file_path) as img:
                                buffer = BytesIO()
                                img.save(buffer, format="JPEG")  # or use img.format if known
                                image_bytes = buffer.getvalue()
                                buffer.close()

                                frame_images_bytes.append((filename, image_bytes))
                        except Exception as e:
                            print(f"Could not read {filename}: {e}")  
            
            
    else:    
        # You can now read the uploaded_file as a byte stream or pass it to your model
        file_bytes = uploaded_file.read()
        frame_images_bytes.append((uploaded_file.name, file_bytes))
        
    # ------------------------------------------------------------------------------------------         
    
    processingmodel_status_placeholder = st.empty()
    
    if uploaded_file is not None and (not uploadedfile_name.endswith(".mp4") or (uploadedfile_name.endswith(".mp4") and len(frame_images_bytes) > 1)):
        # Extract images and conditions from the Excel file if vlm_model_choice == "GEMINI with demonstration"
        extracted_data = None
        geminiusedemos = vlm_model_choice == "GEMINI" and use_demos == "Yes"
        if vlm_model_choice == "GEMINI" and use_demos == "Yes":
            try:
                extracted_data = extract_images_and_conditions(demostration_file)
            except Exception as e:
                st.error(f"You need to upload the Excel file with demonstration examples. Error: {e}")
                
        if vlm_model_choice == "SmolVLM" or (vlm_model_choice == "GEMINI" and use_demos
        == "No") or (geminiusedemos and extracted_data is not None):
            all_results_df = []
            all_annotated_images = []
            result_df = None
            result_img = None
            
            print("Number of frames to process: ", len(frame_images_bytes))
            processingmodel_status_placeholder.success("Running the models...")
            error_inf = None
            for file_name, file_bytes in frame_images_bytes:
                # Pass it to your detection function TODO
                if objdet_model_choice == "YOLOv12" and vlm_model_choice == "GEMINI":  
                    result_df, result_img, error_inf = yolov12_inference(file_bytes, uploaded_file.name, confidence_val, "GEMINI")
                elif objdet_model_choice == "YOLOv12" and vlm_model_choice == "GEMINI" and use_demos == "Yes":
                    result_df, result_img, error_inf = yolov12_inference(file_bytes, uploaded_file.name, confidence_val, "GEMINI with demonstration", extracted_data)
                elif objdet_model_choice == "YOLOv12" and vlm_model_choice == "SmolVLM":
                    result_df, result_img, error_inf = yolov12_inference(file_bytes, uploaded_file.name, confidence_val, "SmolVLM")
                elif objdet_model_choice == "RF-DETR" and vlm_model_choice == "GEMINI":
                    result_df, result_img, error_inf = rfdetr_inference(file_bytes, uploaded_file.name, confidence_val, "GEMINI")
                elif objdet_model_choice == "RF-DETR" and vlm_model_choice == "GEMINI" and use_demos == "Yes":
                    result_df, result_img, error_inf = rfdetr_inference(file_bytes, uploaded_file.name, confidence_val, "GEMINI with demonstration", extracted_data)
                elif objdet_model_choice == "RF-DETR" and vlm_model_choice == "SmolVLM":
                    result_df, result_img, error_inf = rfdetr_inference(file_bytes, uploaded_file.name, confidence_val, "SmolVLM")

                if error_inf is not None:
                    st.error(f"Error during inference on {file_name}: {error_inf}")
                    uploaded_file = None
                    time.sleep(5)
                    st.rerun()
                    
                all_results_df.append(result_df)
                all_annotated_images.append(result_img)
                
                print(f"Processed {file_name} with {len(result_df)} detections")
            
            processingmodel_status_placeholder.empty()
            
            if all_results_df:
                combined_results_df = pd.concat(all_results_df, ignore_index=True)
                
            # Call VLM model for each cropped image
            #result_df = smolvlm_inference(result_df, uploaded_file.name)

            # Show result image
            if len(all_annotated_images) > 1:
                st.subheader("Example Annotated Image Frame")
            else:
                st.subheader("Annotated Image")
            st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))

            # Show result as table
            st.subheader("Detected Building Components")
            edit_result = st.empty()
            submitted = st.empty()
            enable_editing = False
            if len(all_results_df) == 1:
                edit_result = st.toggle("Enable/Disable edit mode for correcting the results", value=False)
                enable_editing = True
                #print("Edit result: ", edit_result)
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
            if enable_editing and edit_result:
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
            if uploadedfile_name.endswith(".mp4"):
                cap.release()  # for OpenCV
                os.remove(tfile.name)  # delete the file
                shutil.rmtree("extracted_frames") # Clean up the folder

            should_export = not edit_result or submitted
            # Set excel file for downloading
            if uploaded_file is not None and should_export:
                # Build DataFrame from session state
                if len(all_results_df) > 1:
                    final_df = combined_results_df
                else:
                    final_df = pd.DataFrame(editable_rows)
                # using openpyxl to create an excel file with images
                wb = Workbook()
                ws = wb.active
                ws.title = "Detections"
                for r_idx, row in enumerate(dataframe_to_rows(final_df, index=False, header=True), start=1):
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
                if uploadedfile_name.endswith(".mp4"):
                    st.download_button(
                        label="Click here to download your Excel from all selected frames",
                        data=output,
                        file_name="result.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                else:
                    st.download_button(
                        label="Click here to download your Excel",
                        data=output,
                        file_name="result.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                
