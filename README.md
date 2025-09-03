# AI-Center-Project: Automated Assessment of Building Component Reusability via Large Vision-Language Models

This project aims to automate building component reuse evaluation by combining object detection and vision-language mode (VLM) techniques to recognize materials, conditions, and joint types of building components.

## Features & Functionality

The application is developed using the Streamlit framework that allows users to upload images or videos for processing. Once uploaded, the system displays the annotated image with detected objects, and generates a table summarizing key attributes such as class label, detection confidence, material, description, and condition. Users can edit the prediction results in the table and export them as an Excel file. In addition, a QR code is also displayed on the interface, enabling users to open the application on mobile devices connected to the same local network.

- Object Detection with:
  - **YOLOv12**
  - **RF-DETR**
- VLM-based understanding with:
  - **SmolVLM**
  - **gemini-2.0-flash**

In the case of Gemini, users can also upload a demonstration Excel file to help guide the model's condition prediction using few-shot learning.


## How to run

You can create a new conda environment using:
```bash
conda create --name environment_name python=3.11
```
And activate the environment:
```bash
conda activate environment_name
```
We use pyTorch cu124, you can install using:
```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
```
Then install all requirements using command:
```bash
pip install -r requirements.txt
```
To run the interface:
```bash
./run_streamlit.sh
```
There are several environment variables defined in the `run_streamlit.sh` script. These variables control:

- **PORT**: The port on which the Streamlit UI will run (default is `8501`).
- **GEMINI_API_KEY**: Your API key for accessing Google Gemini services.
- **CROPPED_IMAGE_DIR**: The directory where cropped detection images will be saved (default is `cropped_detections`).

You can override the defaults by exporting variables or setting them inline when running the script. Example:

```bash
PORT=8502 GEMINI_API_KEY=your-api-key CROPPED_IMAGE_DIR=output ./run_streamlit.sh
```

## Dataset

Detection dataset used in this project can be downloaded from the Hugging Face Hub:

[![Hugging Face](https://img.shields.io/badge/HuggingFace-Dataset-orange?logo=huggingface)](https://huggingface.co/datasets/shutingmi/aic_project4_building_elements)

This dataset consists of **900 original images** collected from the ETH building videos collected by Aria glasses, Excel sheet: `230116_Ernest-Bloch_Inventaire` and web-scraped samples from [gruner-reuse.ch](https://www.gruner-reuse.ch/produkte) using the script **`parse_grunerweb.ipynb`**. The dataset is randomly split into **720 training**, **90 validation**, and **90 test** images.

After applying data augmentations, the final dataset contains a total of **2,340 images**, including:
- **2,160 augmented training samples**
- **90 validation samples**
- **90 test samples**

Condition dataset can be found in `data/condition_data.csv`.


## Object Detection

This contains several Jupyter notebooks supporting the training, evaluation, and testing of object detection models:

- **`model_training.ipynb`**  
  Trains **five different object detection models**, including **YOLOv8 pretrained on COCO**, **YOLOv8 pretrained on OIv7**, **YOLOv11 pretrained on COCO**, **YOLOv12 pretrained on COCO** and **RF-DETR pretrained on COCO**, on the provided dataset.

- **`metric_comparison.ipynb`**  
  Compares performance of non-finetuned **YOLOv8m (OIv7)** vs **Gemini-2.0-flash**, and 5 finetuned models comparison using standard metrics such as **Precision**, **Recall**, **mAP@0.5**, and **mAP@0.5:0.95**.

- **`test_demo.ipynb`**  
  Runs **inference on sample test images**, displays tables and predicted bounding boxes with label.

- **`gemini_detection.ipynb`**  
  Get Gemini-2.0-Flash result for object detection task on validation set.

- **`gemini_detection_reeval.ipynb`**  
  Re-evaluate Gemini-2.0-Flash result after correcting prompt format and unnormalize. Recalculate metrics of Gemini-2.0-Flash for object detection task on validation set.
  
  **`save_frames_from_video.ipynb`** 
  This script will generate frames images from a video.

## Condition Classification
- **`condition_classification_small.ipynb`**
  Train and test CNN model (ResNet) and Vision Transformer (ViT) on our condition dataset.
- **`condition_classification_gemini.ipynb`**
  Test Gemini (w/ few-shot demonstrations) on our condition dataset.
- **`condition_classification_smolvlm.ipynb`**
  Fine-tune and test SmolVLM on our condition dataset.

