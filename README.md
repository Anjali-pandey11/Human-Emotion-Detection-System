# 🔮 MoodLens AI

### Real-Time Facial Emotion Recognition System

MoodLens AI is a deep learning-powered facial emotion recognition application that detects human emotions from live webcam feeds or uploaded images in real time. Built using TensorFlow, MobileNetV2, OpenCV, and Streamlit, the system classifies facial expressions into six emotion categories:


## Emotion classes

😊 Happy | 😡 Angry | 😨 Fear | 😐 Neutral | 😢 Sad | 😲 Surprise

---

## 🚀 Features

✅ Real-Time Webcam Emotion Detection

✅ Image Upload Emotion Analysis

✅ MobileNetV2 Transfer Learning Model

✅ Confidence Score Visualization

✅ Multi-Page Streamlit Interface

✅ Dark Glassmorphism UI Design

✅ Face Detection using OpenCV Haar Cascade

✅ Deep Learning-Based Emotion Classification

---

## 📸 Demo

### Live Camera Mode
- Detects faces from webcam feed
- Predicts emotions in real time
- Displays confidence scores for all classes

### Upload Image Mode
- Analyze uploaded JPG/PNG images
- Detect multiple faces
- Annotated emotion predictions

---

## 🧠 Model Architecture

```text
Input Image (96x96x3)
        │
        ▼
MobileNetV2 (ImageNet Pretrained)
        │
        ▼
GlobalAveragePooling2D
        │
        ▼
Dropout (0.3)
        │
        ▼
Dense (128, ReLU)
        │
        ▼
Dropout (0.3)
        │
        ▼
Dense (6, Softmax)
```


## 🛠️ Tech Stack

| Category | Technology |
|-----------|------------|
| Language | Python |
| Deep Learning | TensorFlow / Keras |
| Transfer Learning | MobileNetV2 |
| Computer Vision | OpenCV |
| Web Framework | Streamlit |
| Data Processing | NumPy |
| Image Handling | Pillow |
| Visualization | Matplotlib |

---

## 📂 Project Structure

```text
MoodLens-AI/
│
├── small_dataset/
│   ├── angry/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
│
├── train.py
├── mobilenet.py
├── mobilenet_emotion.keras
├── mobilenet_emotion_final.keras
├── haarcascade_frontalface_default.xml
├── requirements.txt
└── README.md


## 📊 Training Configuration

| Hyperparameter | Value |
|---------------|--------|
| Image Size | 96 × 96 |
| Batch Size | 32 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Epochs | 20 |
| EarlyStopping | Patience = 5 |
| Validation Split | 20% |

---

## 🔄 Workflow

```text
Image / Webcam
        │
        ▼
Face Detection
(OpenCV Haar Cascade)
        │
        ▼
Preprocessing
(Resize + Normalize)
        │
        ▼
MobileNetV2 Model
        │
        ▼
Softmax Prediction
        │
        ▼
Emotion Label + Confidence Scores

## 🎨 User Interface

MoodLens AI includes:

- Modern Dark Theme
- Glassmorphism Effects
- Animated UI Components
- Live Confidence Bars
- Emotion-Based Color Coding
- Responsive Streamlit Dashboard


## 📈 Future Improvements

- Multi-Face Tracking
- MTCNN Face Detection
- FER-2013 Dataset Integration
- Mobile Deployment (TFLite)
- Docker Deployment
- Emotion Timeline Analytics
- User Authentication
- Cloud Deployment

---

## 📋 Requirements

```text
tensorflow
streamlit
opencv-python
numpy
pillow
matplotlib
scikit-learn
```
