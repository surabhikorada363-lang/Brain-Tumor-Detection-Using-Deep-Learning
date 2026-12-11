# 🧠 Brain Tumor Detection Using Deep Learning

An AI-powered system that classifies brain MRI images into four categories (**Glioma, Meningioma, Pituitary, No Tumor**) using **MobileNetV2 transfer learning**, with **Grad-CAM** visual explanations and an interactive **Streamlit** web app.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is not a medical diagnostic tool and must not replace evaluation by a qualified healthcare professional.

---

## 📸 Grad-CAM Example

The heatmap highlights the image regions that influenced the model's prediction.

![Grad-CAM result](gradcam_result.jpg)

---

## ✨ Features

- **4-class MRI classification:** Glioma, Meningioma, No Tumor, Pituitary
- **Transfer learning** with MobileNetV2 (ImageNet weights), fine-tuned on brain MRI data
- **Class-weighted training** to handle uneven class distribution
- **Data augmentation:** random flip, rotation, and zoom
- **Explainability with Grad-CAM,** showing which regions drove each prediction
- **Streamlit web app:** upload an MRI, get the predicted class, confidence, class probabilities, and heatmap
- **Evaluation scripts:** accuracy, macro/weighted F1, classification report, and confusion matrix

---

## 📊 Results

| Metric | Value |
|---|---|
| Model | MobileNetV2 + class weighting |
| Input size | 224 × 224 × 3 |
| Test images | 1,600 |
| **Test accuracy** | **89.44%** |

Run `python src/evaluate.py` to reproduce the full classification report, per-class recall, and confusion matrix.

---

## 🛠️ Tech Stack

Python · TensorFlow / Keras · OpenCV · NumPy · scikit-learn · Streamlit · Matplotlib · Pillow

---

## 🧱 Model Details

| Setting | Value |
|---|---|
| Base model | MobileNetV2 (ImageNet pretrained) |
| Frozen layers | First 120 layers of the base model |
| Classifier head | Global Average Pooling → Dense(128, ReLU) → Dropout(0.4) → Dense(4, Softmax) |
| Optimizer | Adam (learning rate 1e-5) |
| Loss | Categorical cross-entropy |
| Metrics | Accuracy, Top-2 accuracy |
| Training split | 80% train / 20% validation (seed 42) |
| Batch size | 32 |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint (monitoring validation loss) |
| Epochs | Up to 20 |

---

## 📁 Project Structure

```
Brain-Tumor-Detection/
├── app.py                 # Streamlit web app
├── src/
│   ├── preprocess.py      # Data loading and MobileNetV2 preprocessing
│   ├── model.py           # Model architecture
│   ├── train.py           # Class-weighted training
│   ├── evaluate.py        # Test-set evaluation
│   ├── predict.py         # Single-image prediction + Grad-CAM
│   └── gradcam.py         # Grad-CAM visualization
├── brain_tumor_model_class_weighted.keras   # Trained model
├── gradcam_result.jpg     # Example Grad-CAM output
├── prediction_gradcam.jpg # Example prediction output
├── requirements.txt
└── README.md
```

---

## 🗂️ Dataset

The dataset is **not included** in this repository because of its size. Download a brain tumor MRI dataset with four classes and arrange it like this:

```
Dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

**Dataset source:** [https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset?utm_source=chatgpt.com]

---

## 🚀 How to Run

**1. Clone the repository**

```bash
git clone https://github.com/surabhikorada363-lang/Brain-Tumor-Detection-Using-Deep-Learning.git
cd Brain-Tumor-Detection-Using-Deep-Learning
```

**2. Create a virtual environment and install dependencies**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

**3. Launch the web app** (uses the included trained model)

```bash
streamlit run app.py
```

**4. (Optional) Train, evaluate, or predict from the command line**

Run these from the project root, with the dataset in place:

```bash
python src/train.py        # train the model
python src/evaluate.py     # evaluate on the test set
python src/predict.py      # predict one image and save the Grad-CAM overlay
```

---

## 🔍 How It Works

1. **Preprocessing:** images are resized to 224 × 224 and normalized with MobileNetV2's preprocessing.
2. **Training:** the top layers of MobileNetV2 are fine-tuned with class weights, so under-represented classes are not ignored.
3. **Prediction:** the model outputs a probability for each of the four classes.
4. **Explainability:** Grad-CAM computes gradients of the predicted class with respect to the last convolutional feature map and overlays the resulting heatmap on the MRI.

---

## 🔮 Future Improvements

- Improve accuracy with more training data and further fine-tuning
- Compare against other architectures (EfficientNet, ResNet)
- Add tumor segmentation
- Deploy the app online (Streamlit Community Cloud or Hugging Face Spaces)

---

## 👩‍💻 Author

**Surabhi Korada**
[LinkedIn](https://linkedin.com/in/surabhi-korada) · surabhikorada363@gmail.com
