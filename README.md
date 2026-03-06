# ResNet-18 on CIFAR-10 with Data Augmentation and Grad-CAM

This project implements a full deep learning pipeline for image classification on the CIFAR-10 dataset using PyTorch.

The goal of this project is to explore how training strategies, data augmentation, and model explainability techniques affect classification performance.

---

## Model

ResNet-18 implemented using `torchvision`.

Final layer modified for CIFAR-10 classification.

---

## Dataset

CIFAR-10  
10 classes:
- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

Images are 32×32 RGB.

---

## Training Pipeline

Baseline training:
- ResNet18
- Cross Entropy Loss
- Adam optimizer

Data augmentation:

- RandomCrop(32, padding=4)
- RandomHorizontalFlip
- RandomRotation
- ColorJitter
- RandomErasing
- Normalization

Training schedule:

- 100 epochs
- batch size configurable via config

---

## Results

Final test accuracy:
overall_acc = 87.98%

Per-class accuracy:

| class | accuracy |
|------|------|
airplane | 0.901 |
automobile | 0.939 |
bird | 0.861 |
cat | 0.744 |
deer | 0.883 |
dog | 0.794 |
frog | 0.915 |
horse | 0.910 |
ship | 0.936 |
truck | 0.915 |

---

## Confusion Matrix

Shows most confusion occurs between:

- cat ↔ dog
- bird ↔ deer

Example:

![confusion matrix](outputs/figs/confusion_matrix.png)

---

## Model Explainability (Grad-CAM)

Grad-CAM is used to visualize which image regions the model focuses on during prediction.

Example visualization:

![gradcam example](outputs/figs/gradcam_example.png)

Grad-CAM helps verify that the model focuses on object regions rather than background.

---

## Project Structure
models/
data/
configs/
train.py
evaluate.py
gradcam.py



---

## How to Run

Install dependencies:
pip install -r requirements.txt


Train model:
python train.py


Evaluate model:
python evaluate.py


Generate Grad-CAM:
python gradcam.py


---

## Future Improvements

- MixUp / CutMix
- Cosine learning rate schedule
- larger architectures (ResNet34 / ResNet50)

---

## Tech Stack

- Python
- PyTorch
- torchvision
- NumPy
- Matplotlib