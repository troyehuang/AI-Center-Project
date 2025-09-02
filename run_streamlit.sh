#!/bin/bash
export PATH=$PATH:~/.local/bin

# Default port if none provided
export PORT=${PORT:-8501}
# Default gemini api key if none provided
export GEMINI_API_KEY="AIzaSyDEuCAdJcd4b-tKkX9PJX72vYcVXHcoMr4"
#export GEMINI_API_KEY="AIzaSyBNKg0I1SJ1PiJwF83L_P77yxGjg6by6-U"
# Cropped image directory
export CROPPED_IMAGE_DIR="cropped_detections"

echo "Running Streamlit on port $PORT..."

# Run Streamlit with specified port
streamlit run src/streamlitui.py --server.port=$PORT
