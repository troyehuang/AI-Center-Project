# AI-Center-Project

## Dataset

Dataset used in this project can be downloaded from the Hugging Face Hub:

[![Hugging Face](https://img.shields.io/badge/HuggingFace-Dataset-orange?logo=huggingface)](https://huggingface.co/datasets/shutingmi/aic_project4_building_elements)

This dataset consists of **900 original images** collected from the ETH building videos collected by Aria glasses, Excel sheet: `230116_Ernest-Bloch_Inventaire` and web-scraped samples from [gruner-reuse.ch](https://www.gruner-reuse.ch/produkte) using the script **`parse_grunerweb.ipynb`**. The dataset is randomly split into **720 training**, **90 validation**, and **90 test** images.

After applying data augmentations, the final dataset contains a total of **2,340 images**, including:
- **2,160 augmented training samples**
- **90 validation samples**
- **90 test samples**


## Part 1: Object Detection

This contains several Jupyter notebooks supporting the training, evaluation, and testing of object detection models:

- **`model_training.ipynb`**  
  Trains **five different object detection models**, including **YOLOv8 pretrained on COCO**, **YOLOv8 pretrained on OIv7**, **YOLOv11 pretrained on COCO**, **YOLOv12 pretrained on COCO** and **RF-DETR pretrained on COCO**, on the provided dataset.

- **`metric_comparison.ipynb`**  
  Compares performance of non-finetuned **YOLOv8m (OIv7)** vs **Gemini-2.0-flash**, and 5 finetuned models comparison using standard metrics such as **Precision**, **Recall**, **mAP@0.5**, and **mAP@0.5:0.95**.

- **`test_demo.ipynb`**  
  Runs **inference on sample test images**, displays tables and predicted bounding boxes with label.

- **`requirements.txt`**  
  Lists all **Python dependencies** required to run the notebooks.
