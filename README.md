# Swine Object Detection (Swine_OD)

## Project Overview
This project focuses on object detection for swines using the YOLOv8 architecture.

### Key Contributions:
- **Data Preparation**: Automates downloading and converting Kaggle datasets into YOLO format.
- **Model Training**: Configurable YOLOv8 training using `config.yaml`.
- **Inference**: High-performance detection with optimized post-processing to generate high-quality `submission.csv`.

## Folder Structure
```
swine_OD/       
│
├── README.md                   # Project landing page: Introduction, architecture, usage, and results.
├── requirements.txt            # Environment dependencies list.
├── .gitignore                  # Git exclusion list for large files, datasets, and weights.
├── config.yaml                 # Configuration file: Dataset paths and class names.
│
├── assets/                     # Static assets: Predicted snapshots for demonstration.
│
├── weights/
│   └── best.pt                 # Best performing YOLO weights after training.
│
├── src/                        # Core source code (Modular implementation)
│   ├── data_prep.py            # Dataset downloading (Kaggle), extraction, and YOLO format conversion.
│   ├── train.py                # Model initialization, training, and validation.
│   └── inference.py            # Prediction on test set and CSV generation.
│
└── notebooks/                  # Experimental logs and records.
    └── CVPDL_Hw01.ipynb        # Original development notebook.
```

## How to Run

### 1. Environment Setup
Install the necessary dependencies:
```bash
pip install -r requirements.txt
```

### 2. Data Preparation
Run the script to download data from Kaggle and prepare YOLO-style labels:
```bash
python ./src/data_prep.py
```

### 3. Training
Execute the training process with the configuration:
```bash
python ./src/train.py
```

### 4. Inference
Generate prediction CSV after training:
```bash
python ./src/inference.py
```

## Results
(Add visualizations and results here later)

![Sample Detection Result](./assets/sample_output.png)
