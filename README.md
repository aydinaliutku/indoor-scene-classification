# Indoor Scene Classification

Image classification on the **MIT Indoor Scenes** dataset, comparing a custom convolutional neural network with VGG16 transfer learning.

## Highlights

- 67-class indoor scene classification
- TensorFlow `tf.data` input pipeline
- Training/validation split with reproducible seeds
- Data augmentation
- Custom CNN baseline
- VGG16 transfer learning
- Optional fine-tuning of VGG16 blocks 4 and 5
- Training curves, confusion matrix, metrics JSON, and model export
- No hard-coded local paths and no destructive dataset cleanup

## Dataset

Download the MIT Indoor Scenes dataset and point the CLI to its `Images` directory:

```text
data/Images/
├── airport_inside/
├── artstudio/
├── auditorium/
└── ...
```

The dataset itself is intentionally excluded from version control.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Train the custom CNN

```bash
python src/train.py --dataset-dir data/Images --model cnn --epochs 30
```

## Train VGG16 with a frozen convolutional base

```bash
python src/train.py --dataset-dir data/Images --model vgg16 --fine-tune none --epochs 10
```

## Fine-tune VGG16 blocks 4 and 5

```bash
python src/train.py --dataset-dir data/Images --model vgg16 --fine-tune block4_5 --epochs 10 --learning-rate 1e-5
```

Artifacts are written to `outputs/<run-name>/` by default.

## Design decisions

The original experiments used both a CNN trained from scratch and transfer learning. This refactor keeps that comparison while making the training pipeline reproducible, non-destructive, and portable across machines.
