# SmartMotion-HAR

Human activity recognition on the UCI HAR dataset with a hybrid deep model:

- denoising autoencoder
- 1D CNN
- BiGRU
- attention pooling
- softmax classifier

## What it is

This project classifies six smartphone-based activities from inertial sensor windows. It uses the raw sequence data
instead of the precomputed feature vector so the CNN and recurrent blocks can work directly on temporal structure.

## Why this repo exists

- reproducible code and writeup
- a hybrid model that combines convolution, recurrence, and autoencoding
- ablation support for comparing variants
- a detailed writeup in `reports/`

## Main files

- [src/smartmotion_har/data.py](src/smartmotion_har/data.py) data loading and preprocessing
- [src/smartmotion_har/models.py](src/smartmotion_har/models.py) model definition
- [src/smartmotion_har/train.py](src/smartmotion_har/train.py) training and evaluation loop
- [scripts/train.py](scripts/train.py) train entrypoint
- [scripts/run_ablation.py](scripts/run_ablation.py) ablation entrypoint
- [scripts/evaluate.py](scripts/evaluate.py) checkpoint evaluation
- [reports/final_report.pdf](reports/final_report.pdf) detailed writeup

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the dataset:

```bash
python scripts/prepare_data.py
```

Train the full model:

```bash
python scripts/train.py --download --mode full --output-dir runs/full
```

Run all ablations:

```bash
python scripts/run_ablation.py --download --output-dir runs/ablations
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --checkpoint runs/full/checkpoints/best.pt
```

## Output

Each run saves metrics, confusion matrices, training curves, and the best checkpoint under `runs/`.

## Writeup

The detailed explanation, results, and ablations are in
[reports/final_report.docx](reports/final_report.docx) and [reports/final_report.pdf](reports/final_report.pdf).
