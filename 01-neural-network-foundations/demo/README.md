# Interactive Handwritten Digit Recognition Demo

This module turns the best MLP from the 7,644-run MNIST hyperparameter study into a public browser demo. A visitor draws a digit on a high-resolution canvas; the page converts that drawing into a 28×28 MNIST-style input and runs the trained network locally in the browser.

## Live Demo

**https://mason-su.github.io/machine-learning-lab/**

The page is a static GitHub Pages site. Opening that URL is enough; no local Python environment is required.

The site has three views that share the same drawing and the same loaded weights:

- **Digit Recognition** — draw a digit and read the prediction.
- **Weight Explorer** — inspect trained weights and biases. These values do not change with the current drawing.
- **Activation Explorer** — inspect the current forward pass: input, hidden pre-activations, post-ReLU activations, logits and softmax scores.

## Model selection

The deployed model is the Core-grid winner:

| Item | Value |
| --- | --- |
| Configuration id | `core_e8262e4c52951c` |
| Architecture | 784 → 1024 ReLU → 1024 ReLU → 10 |
| Parameters | 1,863,690 |
| Optimizer | SGD, momentum 0 |
| Learning rate | 0.2, constant |
| Batch size | 16 |
| Epochs | 20 |
| Seed | 1234 |
| Data augmentation | Disabled |
| Historical final validation accuracy | 98.58% |

Selection used the highest **final validation accuracy** in the study, not training speed or parameter count. Local `summary.csv` and `best_models/core.pt` match this configuration. No CNN, third-party checkpoint, or external recognition API is used.

The original sweep stored the **best validation checkpoint**. For this run that checkpoint is epoch 15, with recorded best validation accuracy 98.58%. Re-evaluating the copied checkpoint on the original 5,000-image validation split also gives **98.58%**. After the demo model was frozen, one independent evaluation on the unused 10,000-image MNIST test set gave **98.52%**. These figures are MNIST split accuracies. They are not measurements of unconstrained user handwriting.

## Checkpoint source

The original file remains at:

`01-neural-network-foundations/outputs/hyperparameters/comprehensive/full_2026/best_models/core.pt`

That path is local and gitignored. The demo keeps a copy at `demo/checkpoints/baseline_mlp.pt` and does not modify the original sweep outputs. Retraining is a fallback only if both files are missing; the published demo reuses the original checkpoint.

## Export

`scripts/export_model.py` loads the checkpoint, writes:

- `web/models/baseline_mlp.onnx` — float32 ONNX graph
- `web/models/baseline_mlp.weights.bin` — packed float32 Linear weights and biases
- `web/models/model_config.json` — metadata shown on the page

ONNX Runtime and the packed browser weights were compared with PyTorch on deterministic MNIST test samples. The largest absolute logit difference was about `3.8e-6`.

## Image preprocessing

The drawing canvas is **not** 28×28. The page keeps a high-resolution, HiDPI canvas and converts pixels only at inference time.

**Standard Preprocessing**

1. Composite RGBA onto black and convert to grayscale
2. Detect foreground and a bounding box
3. Crop without dropping ink
4. Resize with the aspect ratio preserved so the long side is about 20 pixels
5. Place the digit in 28×28 and centre it by centre of mass
6. Divide by 255 and flatten row-major to 784

**Basic Resize** scales the whole canvas to 28×28, then applies the same grayscale conversion and `/255` normalization.

Training used `load_mnist(normalize=True)`, which only divides pixels by 255. There is no extra mean/std normalization.

Empty canvases and traces that are too small to count as a digit are rejected. The page does not invent a default class.

## Browser inference

The public site is static. It does **not** start a Python server.

The recommended ONNX Runtime Web path needs a multi-megabyte WASM runtime. This MLP is three dense layers, so the deployed page runs an equivalent float32 forward pass in JavaScript from `baseline_mlp.weights.bin`. That keeps GitHub Pages self-contained, works on ordinary CPUs, and matches PyTorch within the measured tolerance. The ONNX file is still exported and checked.

The model registry currently contains one trained model. A later model can be added by shipping another weight file and registry entry, then optionally comparing predictions on the same canvas input.

The browser forward pass returns every intermediate tensor in one pass: input, Hidden Layer 1 pre-activation and post-ReLU activation, Hidden Layer 2 pre-activation and post-ReLU activation, logits and softmax scores. Hidden-layer maps use a 32×32 display layout. That grid is only an indexing convenience; the neurons are not spatially arranged.

Weight Explorer renders incoming-weight maps on canvas, including 28×28 maps for Hidden Layer 1. Activation Explorer uses a diverging colour scale for pre-activations and a sequential scale for post-ReLU values, with automatic or fixed scaling. Clicking a hidden neuron shows its bias, incoming weights, weighted-input map and the identity `z = sum(input × weights) + bias`, `a = ReLU(z)`. A zero ReLU output on one image is reported as inactive for that input; it is not labelled a dead neuron.

## Repository structure

```text
demo/
  README.md
  requirements.txt
  preprocessing.py
  checkpoints/baseline_mlp.pt
  results/
  scripts/
    train_baseline.py
    export_model.py
    verify_export.py
    mlp.py
  web/
    index.html
    styles.css
    js/
    models/
  tests/
```

## Local development

From `01-neural-network-foundations/demo`:

```powershell
python -m pip install -r requirements.txt
python scripts/train_baseline.py
python scripts/export_model.py
python scripts/verify_export.py
python scripts/export_activations.py
python -m unittest discover -s tests -v
node tests/test_js_inference.mjs
node tests/test_js_activations.mjs
python -m http.server 8765 --directory web
```

Open `http://127.0.0.1:8765/`. The public site does not require this local server.

## Testing

The demo tests cover checkpoint loading, parameter count, validation accuracy, ONNX/JS numerical agreement, empty and extreme canvas inputs, aspect-ratio preservation, `/255` normalization, raw MNIST evaluation, and a canvas-pipeline check on enlarged MNIST digits.

Activation tests compare PyTorch intermediate tensors with the browser forward pass, check neuron-to-weight indexing, and verify `z = sum(weighted input) + bias` and `a = ReLU(z)`.

Browser checks on a local server covered mouse drawing, synthetic touch drawing, undo, clear, brush size, live prediction, manual prediction, preprocessing switching, the 28×28 preview, model loading, empty-input rejection, view switching, neuron inspection, desktop layout, and a mobile viewport. A physical phone was not available in this environment.

## Deployment

GitHub Actions workflow `.github/workflows/pages.yml` publishes `demo/web` to GitHub Pages. Asset URLs are relative so the project-site base path works.

## Limitations

- The network was trained on centred MNIST digits, not on photographs or unconstrained handwriting.
- Softmax scores are model outputs, not calibrated correctness probabilities.
- Basic Resize is included for comparison and is usually weaker on off-centre drawings.
- Live prediction uses a short delay after each stroke; it is not a per-pixel recognizer.
- Physical-device touch behaviour was simulated rather than tested on hardware here.

## Future work

Additional trained models can be registered without rewriting the page: MLP with data augmentation, evolution-strategies or Bayesian-optimization variants, and a CNN baseline. The same preprocessed canvas can later be sent to more than one loaded model for side-by-side comparison.
