# DermaAI – Skin Lesion Classification

An AI-powered web application for skin lesion image classification using Deep Learning and Convolutional Neural Networks (CNNs).

## 📌 Project Overview

**DermaAI** is a graduation project that aims to classify skin lesion images into seven categories using deep learning models.

The project combines multiple CNN architectures with an interactive **Streamlit** web application, allowing users to upload skin lesion images, select a model, and compare predictions across different models.

> **Disclaimer:** DermaAI is an educational and research project. It is not a medical diagnostic tool and should not replace professional medical advice.

## 🎯 Project Objectives

- Build and evaluate multiple deep learning models for skin lesion classification.
- Compare the performance of different CNN architectures.
- Develop an interactive web application using Streamlit.
- Allow users to test individual models and compare their predictions.

## 🧠 Dataset

The project uses the **HAM10000 dataset**, which contains dermatoscopic images of pigmented skin lesions.

The dataset includes seven classes:

| Label | Class | Description |
|---|---|---|
| 0 | AKIEC | Actinic Keratoses and Intraepithelial Carcinoma |
| 1 | BCC | Basal Cell Carcinoma |
| 2 | BKL | Benign Keratosis-like Lesions |
| 3 | DF | Dermatofibroma |
| 4 | MEL | Melanoma |
| 5 | NV | Melanocytic Nevi |
| 6 | VASC | Vascular Lesions |

## 🏗️ Deep Learning Models

The project implements and integrates seven models:

1. Custom CNN
2. VGG16
3. ResNet50
4. MobileNetV2
5. DenseNet121
6. EfficientNetB0
7. InceptionV3

Each model is trained or fine-tuned and evaluated for skin lesion classification.

## 💻 Web Application

The application is built using **Streamlit** and provides two main features:

### 1. Single Model Prediction
- Select one of the available models.
- Upload a skin lesion image.
- Get the model's predicted class and prediction results.

### 2. Compare All Models
- Upload one image.
- Run the image through all seven models.
- Compare their predictions and confidence scores.
- View the comparison results in a visual chart.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- PyTorch
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Git & GitHub
- Git Large File Storage (Git LFS)

## 📂 Project Structure

```text
NTI_Graduation_Project/
│
├── app.py
│
├── models/
│   ├── custom_cnn.pth
│   ├── vgg16_scratch.keras
│   ├── resnet50_scratch.keras
│   ├── mobilenet_v2_full_best.keras
│   ├── densenet121_full_best_fixed.keras
│   ├── efficientnet_b0_final.keras
│   └── inception_v3_final.keras
│
├── utils/
│   └── predict.py
│
├── notebooks/
│
├── test_models.py
├── test_prediction_functions.py
│
├── .gitattributes
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Haneenelfaioumy/NTI_Graduation_Project.git
```

### 2. Navigate to the Project Directory

```bash
cd NTI_Graduation_Project
```

### 3. Install Git LFS

The trained model files are stored using Git Large File Storage.

Install Git LFS from:

https://git-lfs.com/

Then run:

```bash
git lfs install
git lfs pull
```

### 4. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

Install the required project packages:

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 🧪 Testing

The project includes tests for model loading and prediction functions.

Run the model loading tests:

```bash
python -m pytest test_models.py -v
```

Run the prediction function tests:

```bash
python -m pytest test_prediction_functions.py -v
```

## 📊 Model Evaluation

The models are evaluated using classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-Score

The project also provides a comparison interface to explore the predictions of all seven models on the same uploaded image.

## 👥 Team

**NTI Graduation Project – DermaAI**

Developed as part of the National Telecommunication Institute (NTI) training program.

## 🚀 Future Improvements

- Improve model performance and generalization.
- Add more explainability features.
- Enhance the user interface.
- Expand evaluation and testing.
- Deploy the application online.

## ⚠️ Medical Disclaimer

This application is intended for educational and research purposes only. Its predictions are not medical diagnoses. Always consult a qualified healthcare professional for medical evaluation.
