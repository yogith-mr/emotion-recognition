# Facial Emotion Recognition using MobileNetV2

A real-time facial emotion recognition system built with MobileNetV2 and TensorFlow Lite.

## Datasets Used
- FER2013 (~35,000 images, 7 emotions)
- CK+ (920 images, 8 emotions) - 83.5% accuracy

## Emotions Detected
Angry, Contempt, Disgust, Fear, Happy, Sad, Surprise, Neutral

## Tech Stack
- Python 3.11
- TensorFlow 2.21
- MobileNetV2 (Transfer Learning)
- TensorFlow Lite (Inference)
- OpenCV (Webcam)

## How to Run
1. Install dependencies:
2.  Run webcam inference:
    ## Project Structure
- `emotion.py` - Real time webcam inference script
- `ckplus_model.tflite` - Trained TFLite model
- `notebook.ipynb` - Training code on Google Colab
