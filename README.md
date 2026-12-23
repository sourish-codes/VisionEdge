# VisionEdge AI

Live Demo: Launch VisionEdge AI
[https://sourish-codes.github.io/VisionEdge/]

The public demo supports digit recognition, number recognition and Grad-CAM. All nine labs are available in the local edition.

**An independent CPU-first visual intelligence research workbench.**

VisionEdge combines a convolutional digit recognizer trained from random initialization, local transformer OCR, object detection and temporal association, pose/gesture and expression cues, semantic segmentation, multimodal captions, visual similarity retrieval and short-video action classification. The browser workspaces expose model outputs, actual benchmarks, and error cases rather than simulated AI responses.

**Author:** Sourish Saha · [sourish-codes](https://github.com/sourish-codes)

## Project Showcase

### Homepage

![VisionEdge AI Homepage](docs/demo-media/home.jpg)

### Handwritten Digit Recognition

![Digit Recognition](docs/demo-media/digit.jpg)

### Multi-Digit Number Recognition

![Number Recognition](docs/demo-media/number.jpg)

### Grad-CAM Model Explainability

![Grad-CAM](docs/demo-media/grad-cam.jpg)

## User guide

Use the **How to use** corner shortcut or open http://127.0.0.1:8001/guide after starting the server. The [User Guide](docs/USER_GUIDE.md) explains each lab, its inputs, outputs and limits.

## Workspaces

| Lab | Capability | Models / algorithm |
|---|---|---|
| Digit | Single handwritten digit, Grad-CAM explanation, selectable inference engines | Custom PyTorch CNN; ONNX FP32 / calibrated INT8 |
| Number | Separated multi-digit numbers, per-digit inspection, leading zeros | Projection segmentation + custom CNN |
| Text | Single-line English handwriting transcription | Microsoft TrOCR small |
| Object | Images, sampled video, opt-in camera; bounding boxes, approximate tracking and counting | TorchVision SSDLite MobileNetV3 + class-aware IoU |
| Motion | One-person body landmarks, up to two hands, seven gestures, person foreground mask | MediaPipe Pose Landmarker Lite + Gesture Recognizer |
| Expression | Consented visible facial movement cues, not internal emotions | MediaPipe Face Landmarker blendshape grouping |
| Scene | Pixel-aligned semantic masks, fast/quality comparison, image caption | LiteRT DeepLab v3, TorchVision DeepLabV3 MobileNetV3, SmolVLM-256M |
| Visual Search | Temporary gallery; nearest visual neighbors by cosine | Meta DINOv2-small 384-dimensional CLS embeddings |
| Video Action | 16-frame clip-level activity predictions | TorchVision S3D Kinetics-400 |
| Evaluation | Recorded accuracy, latency, size tradeoffs, failures and scope | Actual reproducible reports |

## Measured results

| Experiment | Result | Scope |
|---|---|---|
| Digit CNN accuracy | 98.29%; macro F1 0.9828 | Official 10,000 MNIST test examples; 55,000 train/5,000 validation |
| Number recognition | 91.0% exact; CER 2.71% | 200 synthetic separated held-out number sequences; not paper-photo accuracy |
| Object detection | 106.1 ms median, 176.7 ms p95 | Local CPU example-image inference; not deployment FPS |
| OCR | 15% literal CER; 0/3 exact (spacing/case/punctuation errors) | 3 rendered cursive lines, not independent handwriting |
| Pose / gesture | 32.42 / 24.49 ms median | Two public examples and blank negative, 10 warm calls each |
| Expression cues | 15.80 ms median | One public photo, blank negative; no emotion ground truth |
| Fast vs quality segmentation | 2/3 vs 3/3 expected class presence; ~61 vs ~526 ms median | Three public example images; not pixel mIoU |
| Scene caption | "Dog." in ~29.7 s | One public example, qualitative caption check; CPU is slow |
| Visual search | 3/3 top-1; MRR 1.0; 182.2 ms median embedding | Transformed near-duplicate queries on three public photos |
| Video action | ~836 ms median | One public short clip, no independent labels; 16 frames at ~15 fps |

The digit model was trained and initially evaluated on a cloud Linux CPU; the runtime comparisons and remaining model smoke checks were measured on the Windows laptop. Latencies exclude network/HTTP and initialization, and should not be compared as though all tasks share the same workload. The generated JSON results are under [benchmarks/](benchmarks/).

### Runtime optimization

| Runtime | Test accuracy | p50 CPU | p95 CPU | File size |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 98.29% | 0.474 ms | 0.745 ms | 417.3 KiB |
| ONNX FP32 | 98.29% | 0.088 ms | 0.140 ms | 428.5 KiB |
| ONNX INT8 QDQ | 98.11% | 0.175 ms | 0.261 ms | 125.3 KiB |

Fixed batch 1, two CPU threads, 10,000 common test examples, 1,000 warmed timing examples; 256 training-only calibration samples with seed 2026. ONNX FP32 matched every PyTorch prediction and ran ~5.4× faster on this laptop. INT8 reduced ONNX model-file size by 70.8%, but was not faster than FP32 ONNX. See [optimization report](benchmarks/optimization-report.json). The Digit Lab selects verified ONNX FP32 by default where available and falls back to PyTorch; the number recognizer remains PyTorch-based.

## Architecture

```mermaid
flowchart LR
  B[Browser labs] -->|Bounded local input| API[Loopback HTTP API]
  API --> V[Validation and preprocessing]
  V --> CNN[Digit CNN / ONNX]
  V --> P[Pretrained visual models]
  V --> T[Temporal clips / IoU tracker]
  CNN --> R[Rankings, scores, explanations]
  P --> R
  T --> R
  E[Verified local benchmark reports] --> API
  R --> B
```

See [architecture](docs/ARCHITECTURE.md), [model provenance and limitations](docs/MODELS.md), [interview discussion](docs/INTERVIEW.md), and [security](SECURITY.md).

## Run locally

Verified on Windows with Python 3.14, CPU PyTorch 2.16.0, TorchVision 0.29.2; relative commands also work on supported Linux/macOS environments with platform-specific virtual environment activation. No GPU or paid API is required. Optional pretrained artifacts total roughly 1 GB plus Python dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m visionedge prepare
python -m visionedge train --epochs 3
python -m visionedge.prepare_models
python -m visionedge.optimize
python -m visionedge serve --port 8001
```

Open http://127.0.0.1:8001. The homepage links to all nine labs and the evaluation dashboard. The server binds to loopback only. Model preparation uses public verified TLS downloads; the server uses local files for inference. Do not bypass SSL certificate verification. For the digit-only edition install CPU PyTorch and `requirements-core.txt`, then prepare/train the CNN. Optional models show unavailable until prepared. Model weights are not distributed here.

The training command uses a fixed train/validation/test split; do not choose parameters from the test results. See individual benchmark scripts:
`python -m visionedge.sequence_benchmark`, `detector_benchmark`, `ocr_smoke`, `motion_benchmark`, `expression_benchmark`, `scene_benchmark`, `visual_search_benchmark`, and `action_benchmark` (all with `visionedge.` prefix). These obtain public sample inputs where needed. No raw datasets or pretrained models are committed.

## Testing

```
python -B -m unittest discover -s tests -v
node tests/test_tracker.js
```

The regression suite covers preprocessing, request bounds and consent, fake-model API contracts, model shape, Grad-CAM and runtime selection. Actual local model smoke tests are separately recorded. GitHub Actions is configured for Python 3.12 and 3.14 without downloading optional model weights; CI has not run on GitHub until this repository is published and the workflow completes.

## Responsible scope

A local research portfolio, **not production or surveillance infrastructure**. Expression cues describe visible facial movements, not internal emotion or health. Face matching and biometric identification are not features. User media is processed transiently, camera access is opt-in, and the gallery is session-local. Generated descriptions, scores, approximate tracks and segmentation masks can be wrong. User camera/video browser workflows require user-selected media; automated checks used public fixtures rather than the user's webcam.

## Acknowledgments

MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges ([dataset](https://yann.lecun.com/exdb/mnist/), [paper](https://doi.org/10.1109/5.726791)). Model, dataset and sample provenance with limitations is in [docs/MODELS.md](docs/MODELS.md). Third-party weights/data remain excluded; verify their terms before any redistribution or commercial use.
