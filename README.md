# Indoor Scene Classification

Compare a custom convolutional neural network with VGG16 transfer learning on the MIT Indoor Scenes dataset. The project exports the selected checkpoint, a class mapping, learning curves, and a per-class evaluation report.

| Model | Training strategy |
| --- | --- |
| Custom CNN | Three convolutional blocks trained from scratch |
| VGG16 frozen | Train a classifier on ImageNet-pretrained convolutional features |
| VGG16 fine-tuned | Warm up a frozen base, then train the classifier and blocks 4 and 5 together |

## Setup and data

Requires Python 3.10+. Install the dependencies in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
```

Download [MIT Indoor Scenes](https://www.mit.edu/~torralba/indoor.html), extract the `Images/` directory and download `TrainImages.txt` and `TestImages.txt` from the same page for the published partition. Each image sits in the folder for its class. The source dataset contains 67 indoor categories and is distributed by MIT for research use.

```text
data/
├── Images/
│   ├── airport_inside/
│   ├── artstudio/
│   └── auditorium/
├── TrainImages.txt
└── TestImages.txt
```

## Train and evaluate

Run the CNN against the published partition.

```bash
python src/train.py --dataset-dir data/Images --train-list data/TrainImages.txt --test-list data/TestImages.txt --model cnn --epochs 30
```

Use the same manifests for a controlled comparison with VGG16. This command trains the classifier for three warmup epochs before opening blocks 4 and 5. Use `--fine-tune none` for a frozen-base run.

```bash
python src/train.py --dataset-dir data/Images --train-list data/TrainImages.txt --test-list data/TestImages.txt --model vgg16 --fine-tune block4_5 --warmup-epochs 3 --epochs 10
```

When you provide both manifests, checkpoint selection uses a stratified validation subset of the training manifest. Evaluation runs on the separate test manifest. With directory input alone, the CLI creates a stratified 80/20 training/validation split and labels its metrics as validation. The first VGG16 run downloads ImageNet weights.

## Inspect and run inference

The run directory includes `final.keras`, its ordered `classes.json`, `run_summary.json`, `classification_report.json`, a confusion matrix, and training curves. The exported model is the checkpoint with the lowest validation loss across the available training phases.

```bash
python src/predict.py --model outputs/cnn/final.keras --image path/to/scene.jpg --top-k 3
python -m unittest discover -s tests
```

Both pipelines were exercised with a two-class smoke dataset. Reproduce the full benchmark with the MIT images and manifests above.

## Credits

Ariadna Quattoni and Antonio Torralba, *Recognizing Indoor Scenes*, CVPR 2009. See [LICENSE](LICENSE) for the project code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
