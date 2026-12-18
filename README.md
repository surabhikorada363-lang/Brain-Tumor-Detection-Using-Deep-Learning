# 🧠 Brain Tumor Detection Using Deep Learning

An AI-powered Brain Tumor Detection and Classification system built using **MobileNetV2 Transfer Learning**. The application analyzes brain MRI images and classifies them into four categories: **Glioma, Meningioma, Pituitary, and No Tumor**.

The project combines class-weighted model training, image preprocessing, prediction confidence scores, and **Grad-CAM explainability** in an interactive Streamlit application.

> ⚠️ **Disclaimer:** This project is intended for educational and research purposes only. It is not a medical diagnostic tool and must not replace professional medical evaluation.

---

## 📸 Application Screenshots

### 1. Application Homepage
![Application Homepage](screenshots/01_homepage.png)

### 2. MRI Image Upload
![MRI Upload](screenshots/02_upload.png)

### 3. Brain MRI Image
![MRI Image](screenshots/03_MRI_image.png)

### 4. Tumor Prediction Result
![Prediction Result](screenshots/04_prediction.png)

### 5. Grad-CAM Visualization
![Grad-CAM Visualization](screenshots/05_gradcam.png)

### 6. Overall Application
![Overall Application](screenshots/06_overall.png)

---

## ✨ Key Features

- **Four-Class Classification:** Identifies Glioma, Meningioma, Pituitary, and No Tumor categories.
- **Transfer Learning:** Uses ImageNet-pretrained MobileNetV2.
- **Class-Weighted Training:** Applies class weights to help address class imbalance.
- **Data Augmentation:** Uses random horizontal flipping, rotation, and zoom.
- **Prediction Confidence:** Displays the predicted class and class-wise probability scores.
- **Grad-CAM Explainability:** Generates heatmaps highlighting image regions that influence model predictions.
- **Interactive Streamlit Application:** Allows users to upload MRI images and view predictions with visual explanations.
- **Model Evaluation:** Includes accuracy, precision, recall, F1-score, and a confusion matrix.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | MobileNetV2 |
| Image Processing | OpenCV, Pillow |
| Numerical Computing | NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Explainable AI | Grad-CAM |
| Version Control | Git, GitHub |

---

## 🧠 Model Architecture

The project uses **MobileNetV2**, pretrained on ImageNet, as the base feature extractor. A custom classification head is added to classify MRI images into four categories.

### Architecture Overview

1. Input MRI image (224 × 224 × 3).
2. MobileNetV2 feature extraction.
3. Global Average Pooling.
4. Dense layer with 128 neurons and ReLU activation.
5. Dropout layer (0.4).
6. Output layer with four neurons and Softmax activation.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Base Model | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Frozen Layers | First 120 layers |
| Trainable Layers | Remaining base-model layers |
| Optimizer | Adam |
| Learning Rate | 0.00001 |
| Loss Function | Categorical Cross-Entropy |
| Batch Size | 32 |
| Maximum Epochs | 20 |
| Validation Split | 20% |
| Random Seed | 42 |
| Class Weighting | Enabled |
| Early Stopping | Enabled |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Model Checkpoint | Best validation loss |

---

## 📊 Dataset Information

The project uses a Brain Tumor MRI dataset containing four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

### Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Training and Validation Source | 5,600 |
| Training Images (80%) | 4,480 |
| Validation Images (20%) | 1,120 |
| Independent Testing Images | 1,600 |
| **Total Unique Images** | **7,200** |

The original training folder was divided into training and validation subsets using an 80:20 split. The independent testing folder was kept separate and used for final model evaluation.

### Dataset Source

The dataset was obtained from Kaggle:

[Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The dataset is not included in this GitHub repository. Download it from Kaggle and organize the folders according to the structure expected by the preprocessing scripts.

---

## 📈 Model Performance

The trained model was evaluated using an independent test dataset containing **1,600 MRI images**.

### Overall Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **89.44%** |
| Macro F1-Score | **89.18%** |
| Weighted F1-Score | **89.18%** |
| Correct Predictions | 1,431 |
| Incorrect Predictions | 169 |

### Class-Wise Performance

| Tumor Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Glioma | 95.11% | 77.75% | 85.56% |
| Meningioma | 86.70% | 81.50% | 84.02% |
| No Tumor | 89.16% | 98.75% | 93.71% |
| Pituitary | 87.89% | 99.75% | 93.44% |

These results represent performance on the independent test dataset and should not be interpreted as clinical diagnostic accuracy. Performance may vary depending on image quality, dataset characteristics, and differences between training images and real-world MRI images.

### Evaluation

To reproduce the evaluation, run:

```bash
python src/evaluate.py
```

---

## 🔍 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to provide visual explanations of model predictions.

It uses gradients flowing into the final convolutional feature map to identify image regions that contribute to the predicted class.

The generated heatmap is overlaid on the original MRI image to visualize which regions influenced the model's prediction.

**Note:** Grad-CAM visualizations explain aspects of model behaviour. They do not establish the presence or absence of a medical condition.

---

## 📁 Project Structure

```text
Brain-Tumor-Detection-Using-Deep-Learning/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
│
└── screenshots/
    ├── 01_homepage.png
    ├── 02_upload.png
    ├── 03_MRI_image.png
    ├── 04_prediction.png
    ├── 05_gradcam.png
    └── 06_overall.png
```

---

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/surabhikorada363-lang/Brain-Tumor-Detection-Using-Deep-Learning.git

cd Brain-Tumor-Detection-Using-Deep-Learning
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Trained Model

The trained model file is:

```text
brain_tumor_model_class_weighted.keras
```

Place the model in the project root directory, alongside `app.py`, if that is the path configured in the application.

**Model Availability:** The trained model is not currently included in this public repository. It must be obtained separately before running the application. A model download link can be added here once the model is hosted.

### 5. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

---

## ⚙️ Training and Evaluation

Run the following commands from the project root directory.

### Train the Model

```bash
python src/train.py
```

### Evaluate the Model

```bash
python src/evaluate.py
```

### Perform Single-Image Prediction

```bash
python src/predict.py
```

Ensure that the dataset and trained model paths match the configuration in the source files before executing these commands.

---

## 🔮 Future Improvements

- Experiment with advanced architectures such as EfficientNet and ResNet.
- Improve model performance through further training and fine-tuning.
- Explore brain tumor segmentation.
- Enhance explainability and model evaluation.
- Deploy the application using Streamlit Community Cloud or Hugging Face Spaces.

---

## 👩‍💻 Author

**Surabhi Korada**

- **GitHub:** [surabhikorada363-lang](https://github.com/surabhikorada363-lang)
- **LinkedIn:** [Surabhi Korada](https://www.linkedin.com/in/surabhi-korada/)
- **Email:** surabhikorada363@gmail.com

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback.
