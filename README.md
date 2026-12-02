# Indoor Scene Classification

Compare a custom convolutional neural network with VGG16 transfer learning on the MIT Indoor Scenes dataset. The project exports the selected checkpoint, a class mapping, learning curves, and a per-class evaluation report.

## MIT67 benchmark

All runs used the official 67-class partition, with 4,288 training images, 1,072 validation images from the training manifest, and 1,340 held-out test images. This CPU run used 64 × 64 inputs, seed 42, and five epochs per strategy.

| Strategy | Test accuracy | Test macro F1 | Fit time (s) |
| --- | ---: | ---: | ---: |
| Custom CNN | 4.2% | 1.5% | 28.6 |
| VGG16 frozen | 28.9% | 27.4% | 178.5 |
| VGG16, blocks 4–5 fine-tuned | 22.9% | 18.8% | 240.3 |

Both VGG16 runs use normalized pooled features. The frozen model had the highest macro F1 under this resolution, learning-rate schedule, and epoch budget. The low CNN score shows how little the from-scratch model learned in five epochs. The [run record](examples/mit67/benchmark.json) lists the model settings, input digests, environment, and full-precision results.

![Training and validation loss over five epochs for the frozen VGG16 run](examples/mit67/frozen-vgg16-loss.png)

| Actual class | Frozen VGG16 top three |
| --- | --- |
| Inside subway | Inside bus (13.3%), inside subway (12.9%), shoe shop (12.0%) |
| Subway station | Train station (35.2%), staircase (27.4%), indoor pool (6.6%) |
| Airport interior | Train station (61.1%), airport interior (19.7%), auditorium (6.8%) |

The examples show overlapping visual layouts among transit classes. Per-class metrics and the original scored examples are available for the [CNN](examples/mit67/cnn-classes.json) ([examples](examples/mit67/cnn-predictions.json)), [frozen VGG16](examples/mit67/vgg16_none-classes.json) ([examples](examples/mit67/vgg16_none-predictions.json)), and [fine-tuned VGG16](examples/mit67/vgg16_block4_5-classes.json) ([examples](examples/mit67/vgg16_block4_5-predictions.json)).

## Models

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

Download [MIT Indoor Scenes](https://www.mit.edu/~torralba/indoor.html), extract the `Images/` directory and download `TrainImages.txt` and `TestImages.txt` from the same page for the published partition. Each image sits in the folder for its class. The source dataset contains 67 indoor categories and is distributed by MIT for research use. The recorded run obtained the images from a [dataset mirror](https://www.kaggle.com/datasets/itsahmad/indoor-scenes-cvpr-2019) and verified that all 6,700 official manifest paths were present.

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

### Reproduce the CPU comparison

```bash
export CUDA_VISIBLE_DEVICES=-1 TF_NUM_INTRAOP_THREADS=7 TF_NUM_INTEROP_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7
common=(--dataset-dir data/Images --train-list data/TrainImages.txt --test-list data/TestImages.txt
        --image-size 64 --batch-size 32 --seed 42 --output-dir outputs/mit67)
python src/train.py "${common[@]}" --model cnn --epochs 5
python src/train.py "${common[@]}" --model vgg16 --normalize-features --epochs 5 --learning-rate 0.001
python src/train.py "${common[@]}" --model vgg16 --normalize-features --fine-tune block4_5 --warmup-epochs 2 --epochs 3 --learning-rate 0.00003
```

Fit time covers training, validation and checkpoint writes. Fine-tuning also includes the warm-up phase and its checkpoint reload. The reference host was an AMD EPYC 9V74 CPU.

## Inspect and run inference

The run directory includes `final.keras`, its ordered `classes.json`, `run_summary.json`, `classification_report.json`, `prediction_examples.json` with top-three scores for common errors, a confusion matrix, and training curves. The exported model is the checkpoint with the lowest validation loss across the available training phases.

```bash
python src/predict.py --model outputs/cnn/final.keras --image path/to/scene.jpg --top-k 3
python -m unittest discover -s tests
```

CI exercises each strategy on a two-class smoke dataset. The benchmark above uses the complete published partition.

## Credits

Ariadna Quattoni and Antonio Torralba, *Recognizing Indoor Scenes*, CVPR 2009. See [LICENSE](LICENSE) for the project code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
