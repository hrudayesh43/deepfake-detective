# DeepFake Detective

### Explainable Deep Learning for Facial Image Forensics

DeepFake Detective is an experimental computer-vision project that investigates whether a facial image may be manipulated. It uses a transfer-learned **EfficientNet-B0** classifier and **Grad-CAM** visualisations to make image-level predictions easier to inspect.

> **Research prototype:** A prediction is not proof that an image is real or fake. The current model was developed using a limited subset of FaceForensics++ and may not generalise to other manipulation methods, datasets, image sources, or compression levels.

## Project Overview

The current workflow is:

1. Sample frames from real and manipulated videos.
2. Detect and crop faces, then resize crops to 224 × 224 pixels.
3. Train an EfficientNet-B0 binary classifier using transfer learning.
4. Evaluate predictions on a group-separated held-out test split.
5. Generate Grad-CAM heatmaps to inspect regions that influence a prediction.
6. Use a Streamlit interface to upload an image and view a prediction, class scores, and visual explanation.

The application detects a face in an uploaded image and uses the largest detected face crop for inference. Face detection can fail on profile views, occlusions, small faces, or low-quality images.

## Technology Stack

- Python
- PyTorch
- EfficientNet-B0
- OpenCV
- Grad-CAM
- Scikit-learn
- Streamlit
- NumPy, Pandas and Matplotlib

## Current Implementation

| Component | Current approach |
|---|---|
| Image preprocessing | OpenCV Haar Cascade face detection and padded face crops |
| Input size | 224 × 224 pixels |
| Classifier | EfficientNet-B0 with a two-class output layer |
| Training framework | PyTorch |
| Data augmentation | Horizontal flip, rotation, colour variation, compression-aware augmentation |
| Explainability | Grad-CAM |
| Evaluation | Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix |
| User interface | Streamlit |

## Dataset

The initial experiments use the **FaceForensics++ Deepfakes C40 subset**.

- 40 original videos and 40 manipulated Deepfakes videos
- 1,341 extracted face images after preprocessing: 671 real and 670 fake
- Group-aware train, validation, and test partitions, keeping paired source-video groups separate

The held-out test partition contains 196 face images from only three source-video pair groups. This is a small test set, so its metrics should be treated as preliminary rather than as evidence of broad real-world performance.

The FaceForensics++ dataset is not included in this repository. Obtain it through the dataset provider and follow its access terms and licence. Do not upload dataset videos or extracted face images to this repository.

## Preliminary Results

The baseline EfficientNet-B0 model was evaluated on the held-out test split.

| Metric | Result |
|---|---:|
| Accuracy | 71.94% |
| Precision | 74.71% |
| Recall | 66.33% |
| F1-score | 70.27% |
| ROC-AUC | 79.34% |

### Confusion Matrix

| | Predicted real | Predicted fake |
|---|---:|---:|
| Actual real | 76 | 22 |
| Actual fake | 33 | 65 |

A separate five-fold group-aware cross-validation experiment on the development data produced a mean ROC-AUC of 0.945 (standard deviation 0.037).

This cross-validation result is **not** the independent test score and should not be compared as if it were measured on the same held-out test partition.

These results describe this dataset and experimental setup only. In particular, the baseline missed 33 of the 98 fake test images, showing that false negatives remain an important limitation.

## Explainability

Grad-CAM produces a class-specific heatmap from the model's feature maps and gradients. It is intended to help inspect which image regions influence the classifier.

A heatmap does not prove that the model has learned manipulation-specific evidence, nor does it establish the authenticity of an image.

Selected visualisations and evaluation outputs are stored in the `results/` directory where included in the repository.

## Run the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/hrudayesh43/deepfake-detective.git
cd deepfake-detective
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install a PyTorch build compatible with your Python version and hardware from the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Then install the project's remaining dependencies:

```bash
pip install -r requirements.txt
```

If the pinned PyTorch or computer-vision package versions in `requirements.txt` do not match your platform, install compatible versions before running the application.

### 4. Add the trained checkpoint

The application expects the baseline model checkpoint at:

```text
models/efficientnet_b0_best.pth
```

Model checkpoints are intentionally excluded from this Git repository because of their size. Train the model using the project scripts or place your own compatible checkpoint at that path.

The checkpoint must match the EfficientNet-B0 architecture and two-class classifier used by the app.

### 5. Launch Streamlit

```bash
streamlit run src/app.py
```

Open the local URL printed in your terminal.

## Repository Structure

```text
deepfake-detective/
├── src/                 # Application, preprocessing, training and evaluation code
├── results/             # Selected plots, metrics and analysis outputs
├── requirements.txt     # Python dependency snapshot
├── .gitignore           # Excludes datasets, checkpoints and local files
└── README.md
```

The raw and processed datasets, split CSVs, virtual environment, and model checkpoint files are excluded from version control.
## Application Preview

### Image Upload Workspace
![Upload Interface](docs/images/app-upload-workspace.png)

### Prediction Results
![Prediction Results](docs/images/prediction-results.png)

### Grad-CAM Explainability
![Grad-CAM](docs/images/gradcam-explanation.png)
## Current Limitations and Future Work

- The first model was trained on one manipulation category from FaceForensics++.
- The held-out test set contains only three source-video pair groups.
- Performance on arbitrary images from the internet has not been established.
- Haar Cascade face detection may miss difficult face views or image conditions.
- More diverse, licensed datasets and external benchmark evaluation are needed to study cross-dataset generalisation.
- Future work includes additional manipulation types, stronger face detection, improved robustness testing, and further model evaluation.

## Responsible Use

Use this project for research and educational experimentation.

Do not use its predictions as the sole basis for decisions about a person's identity, reputation, or the authenticity of evidence. Verify important claims using independent evidence and appropriate forensic methods.

## Author

**Koyya Hrudayesh Venkata Sai Reddy**

[GitHub Repository](https://github.com/hrudayesh43/deepfake-detective)
