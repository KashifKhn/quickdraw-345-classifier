# Quick Draw 345-Category Doodle Classifier — TFLite

A doodle recognition model trained on all **345 Google Quick Draw categories**, exported as TFLite for **Flutter on-device offline inference**. No internet connection required at inference time.

- **Kaggle Notebook**: [quickdraw-345-doodle-classifier-tflite](https://www.kaggle.com/code/zarqankhn/quickdraw-345-doodle-classifier-tflite)
- **HuggingFace Model**: [zarqankhn/quickdraw-345-tflite](https://huggingface.co/zarqankhn/quickdraw-345-tflite)

---

## Results

| Metric | Score |
|---|---|
| Top-1 Accuracy | **76.19%** |
| Top-3 Accuracy | **89.51%** |
| Top-5 Accuracy | **92.26%** |
| Top-10 Accuracy | **94.55%** |
| TFLite Float16 Accuracy | **76.40%** |

| Model File | Format | Size |
|---|---|---|
| `quickdraw_model.tflite` | Float16 | 8.44 MB |
| `quickdraw_model_int8.tflite` | Int8 | 4.34 MB |

---

## Architecture — SE-ResNet

Custom **Squeeze-and-Excitation ResNet** built from scratch for 28×28 grayscale input.

```
Input: (28, 28, 1)
 └─ Conv2D(64, 3) + BN + ReLU
 └─ ResBlock(64) × 2 → SE Block
 └─ ResBlock(128, stride=2) + ResBlock(128) × 2 → SE Block
 └─ ResBlock(256, stride=2) + ResBlock(256) × 2 → SE Block
 └─ GlobalAveragePooling2D
 └─ Dropout(0.3) → Dense(256) + BN + ReLU
 └─ Dropout(0.3) → Dense(345, softmax)
```

- **Parameters**: ~3M
- **Input**: 28×28 grayscale, float32, normalized to [0, 1]
- **Output**: softmax over 345 classes

---

## Training Details

| Setting | Value |
|---|---|
| Dataset | Google Quick Draw numpy bitmaps (GCS) |
| Samples per class | 8 000 |
| Total training samples | 2 346 000 |
| Validation samples | 414 000 |
| Batch size | 1 024 |
| Epochs | 60 |
| Optimizer | Adam + Warmup Cosine Decay |
| LR | 1e-3 (warmup 3 epochs → cosine decay) |
| Augmentation | Rotation ±8%, Translation ±8%, Zoom -5%/+10% |
| Hardware | Kaggle GPU P100 |
| Training time | 657 minutes (~11 hours) |

---

## Repository Structure

```
quickdraw-345-classifier/
├── train.py                      # Clean training script (run on Kaggle GPU)
├── notebook.ipynb                # Notebook version with markdown sections
├── README.md
├── .gitignore
└── model/
    ├── quickdraw_model.tflite    # 8.44 MB — float16, recommended for Flutter
    ├── quickdraw_model_int8.tflite  # 4.34 MB — int8, smallest/fastest
    ├── labels.txt                # 345 class names, one per line (alphabetically sorted)
    ├── categories.txt            # Raw category list from Google
    ├── model_metadata.json       # Full metadata: accuracy, input spec, categories
    └── training_history.json     # Loss and accuracy per epoch (60 epochs)
```

---

## How to Train

The training script is designed to run on a Kaggle GPU notebook (P100 or T4).

1. Create a new Kaggle notebook and enable GPU accelerator.
2. Upload `train.py` or paste the contents of `notebook.ipynb`.
3. Run — training takes approximately 10–11 hours on a P100.
4. Output files are saved to `/kaggle/working/`.

**Dependencies** (pre-installed on Kaggle):
- TensorFlow 2.x
- NumPy

No additional `pip install` required.

---

## Flutter Integration

### 1. Add dependency

```yaml
# pubspec.yaml
dependencies:
  tflite_flutter: ^0.10.4
```

### 2. Add model files to assets

```yaml
flutter:
  assets:
    - assets/quickdraw_model.tflite
    - assets/labels.txt
```

### 3. Inference code

```dart
import 'package:tflite_flutter/tflite_flutter.dart';

class DoodleClassifier {
  late Interpreter _interpreter;
  late List<String> _labels;

  Future<void> load() async {
    _interpreter = await Interpreter.fromAsset('quickdraw_model.tflite');
    final raw = await rootBundle.loadString('assets/labels.txt');
    _labels = raw.trim().split('\n');
  }

  // input: Float32List of length 784 (28*28), values normalized to [0.0, 1.0]
  // white background = 1.0, black stroke = 0.0
  List<MapEntry<String, double>> predict(List<double> pixels) {
    final input = [pixels.reshape([1, 28, 28, 1])];
    final output = List.filled(345, 0.0).reshape([1, 345]);
    _interpreter.run(input, output);
    final probs = (output[0] as List).cast<double>();
    final indexed = List.generate(probs.length, (i) => MapEntry(_labels[i], probs[i]));
    indexed.sort((a, b) => b.value.compareTo(a.value));
    return indexed.take(5).toList();
  }
}
```

**Input spec:**
- Shape: `[1, 28, 28, 1]`
- dtype: `float32`
- Range: `[0.0, 1.0]` — white background is `1.0`, drawn strokes are `0.0`
- Normalize raw uint8 pixel values by dividing by 255.0

---

## Model Files on HuggingFace

All model artifacts are published at:  
**[https://huggingface.co/zarqankhn/quickdraw-345-tflite](https://huggingface.co/zarqankhn/quickdraw-345-tflite)**

Files available for direct download:
- `quickdraw_model.tflite` — float16, recommended
- `quickdraw_model_int8.tflite` — int8, smallest
- `labels.txt` — 345 class names
- `model_metadata.json` — full metadata

---

## Dataset

The model uses the [Google Quick Draw Dataset](https://github.com/googlecreativelab/quickdraw-dataset) numpy bitmap files, downloaded directly from Google Cloud Storage at training time. No local dataset download is required before running `train.py`.

---

## License

Model weights and code are released under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).  
The Quick Draw dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
