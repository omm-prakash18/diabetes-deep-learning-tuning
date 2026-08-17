# 🩺 Diabetes Classification & Neural Network Hyperparameter Tuning

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Keras](https://img.shields.io/badge/Keras-3.x-D00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

An end-to-end Deep Learning & Hyperparameter Tuning project for binary classification on the **Pima Indians Diabetes Dataset** (`diabetes.csv`). Features robust data cleaning, class-conditioned median imputation, anti-overfitting regularizations, automated KerasTuner search, and safe PyTorch 2.x tensor checkpointing.

---

## 📊 Performance Benchmark

| Metric | PyTorch Regularized Model | KerasTuner (`Hyperband`) Model |
| :--- | :---: | :---: |
| **Test Accuracy** | **88.79%** | **86.21%** |
| **Test ROC-AUC** | **0.9493** | **0.9281** |
| **Test Loss (BCE)** | **0.3039** | **0.3254** |
| **Anti-Overfitting** | Early Stopping (Epoch 28) + L2 Decay | Early Stopping + Dropout (0.1–0.2) |

---

## 📁 Repository Structure

```text
├── diabetes.csv                    # Pima Indians Diabetes Dataset
├── diabetes_pytorch_tuning.ipynb   # PyTorch regularized pipeline with early stopping & plots
├── diabetes_keras_tuner.ipynb      # Automated KerasTuner (Hyperband) search pipeline
├── diabetes_pytorch_model.pth      # Safe PyTorch 2.x serialized model checkpoint
├── diabetes_keras_model.keras      # Saved Keras model artifact
└── README.md                       # Project documentation
```

---

## 🚀 Key Features

* **Data Cleaning & Imputation**: Detects zero-value physiological measurement anomalies (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) and applies class-conditioned median imputation.
* **Feature Standardization**: Stratified 70/15/15 split with `StandardScaler` fitted exclusively on training samples to eliminate data leakage.
* **Anti-Overfitting Design**:
  * **Early Stopping**: Restores optimal model weights at the minimum validation loss.
  * **L2 Weight Decay Regularization**: Constrains weight growth to maintain smooth decision boundaries.
  * **Dropout & BatchNorm**: Deactivates redundant feature paths and stabilizes internal activations.
* **PyTorch 2.x Safe Serialization**: Serializes scalar normalization metrics as PyTorch tensors, permitting default `torch.load(..., weights_only=True)` loads without unpickling security errors.

---

## 💻 Quick Start

### 1. Environment Setup
```bash
git clone https://github.com/your-username/diabetes-deep-learning-tuning.git
cd diabetes-deep-learning-tuning
pip install torch keras keras-tuner pandas numpy scikit-learn matplotlib seaborn
```

### 2. Run Notebooks
Open either Jupyter notebook to inspect or re-execute the pipelines:
```bash
jupyter notebook diabetes_pytorch_tuning.ipynb
```

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
