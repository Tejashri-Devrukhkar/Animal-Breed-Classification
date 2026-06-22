# 🐄🔍 Cattle Breed Prediction System 🚀 | Computer Vision + Deep Learning Project

A Computer Vision and Deep Learning project that identifies cattle breeds from a single image using a trained EfficientNet model. Users can upload a cattle image through a simple web interface and receive the predicted breed along with confidence scores.

<img width="1496" height="909" alt="image" src="https://github.com/user-attachments/assets/2e7dfc11-6fe3-4562-984c-692d6283228f" />

## 🚀 Features

- 📸 Upload cattle images (JPG, PNG)
- 🤖 Deep Learning-based breed prediction
- ⚡ Fast and user-friendly web interface
- 📊 Confidence score for predictions
- 🖼️ Image preview before prediction
- 🐄 Supports multiple cattle breeds
- 💻 Local inference using trained model

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- EfficientNet
- NumPy
- OpenCV
- Streamlit
- HTML, CSS, JavaScript

---

## 📂 Project Structure

```text
Animal-Breed-Classification/
│
├── data/                  # Dataset and preprocessing files
├── train.py               # Model training script
├── web_app.py             # Web application
├── chatbot.py             # Assistant module
├── index.html             # Frontend interface
├── README.md
│
└── model/                 # Trained model files
```

---

## 📸 Application Preview

The system allows users to:

1. Upload a cattle image.
2. Preview the selected image.
3. Click **Predict Breed**.
4. View the predicted breed and confidence score.

---

## 🧠 Model Information

The classification model is built using:

- EfficientNet Architecture
- Transfer Learning
- Image Size: **224 × 224**
- TensorFlow/Keras Framework

The model was trained on labeled cattle breed images and optimized for accurate breed recognition.

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/Animal-Breed-Classification.git
cd Animal-Breed-Classification
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python web_app.py
```

or

```bash
python app.py
```

---

## 📊 Use Cases

- Livestock Management
- Agricultural Research
- Breed Documentation
- Educational Deep Learning Projects
- Computer Vision Demonstrations

---

## 🎯 Future Improvements

- Mobile-friendly interface
- More cattle breeds
- Cloud deployment
- Real-time camera prediction
- Disease detection integration

---

## 👩‍💻 Author

**Tejashri Devrukhkar**

B.Tech in Artificial Intelligence & Data Science

GitHub: https://github.com/Tejashri-Devrukhkar

---

This project is developed for educational and research purposes.
