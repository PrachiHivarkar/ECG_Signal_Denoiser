# ECG Signal Denoising using CAE-SCA

## Overview
This project implements a Convolutional Autoencoder with Sequential and Channel Attention (CAE-SCA) to denoise ECG signals using PyTorch. The model is designed for real-time edge device deployment.

## Setup
1. Clone the repo and navigate to the folder.
2. Create a Python virtual environment and activate it.
3. Install dependencies:
4. Prepare data by downloading raw ECG datasets and preprocess them into `data/processed`.

## Run
- Train: `python train.py`
- Test: `python test.py`
- Inference: `python inference.py`

## Folder Structure
- `models/` - Model architecture
- `utils/` - Data loading, preprocessing, metrics, and visualization
- `data/` - Raw and processed ECG data
- `configs/` - Configuration files
- `checkpoints/` - Saved model weights

## License
MIT License
