# Architecture

The backend is a Python standard-library ThreadingHTTPServer bound to 127.0.0.1. All routes are allowlisted; POST requires JSON, validates Host/Origin, rejects cross-site requests, bounds request sizes, checks image format and dimensions, and never persists user uploads. The optional model runners are lazy-loaded; preprocessing and inference are serialized to avoid unsafe concurrent model state. The slow local VLM has a separate lock.

- **Digit model:** 2 convolution/pooling blocks, dense classifier, 105,866 parameters. MNIST 28×28 tensors in [0,1]. Browser 56×56 drawing is normalized, centered, and translated by ink center of mass. PyTorch/ONNX scores are softmax outputs, not calibrated probabilities. Grad-CAM differentiates the predicted class with respect to the final convolutional activation; no parameter updates.
- **Sequences:** horizontal projection segmentation, isolated noise removal, per-digit normalization, batch inference, stable reading order.
- **Object tracking:** class-aware greedy IoU, two missed frames before expiry, short-lived IDs; re-entry and occlusion may overcount.
- **Visual media:** browser decodes chosen photos/videos to bounded RGB frames. Server uses verified checkpoints with local-only loaders. Cameras start only through an explicit browser click, audio is disabled, user may stop and clear the preview.
- **Motion/expressions:** pose and hand landmarks, visible expression blendshape grouping, consent for facial cues. No face embeddings, identity, biometric tracking or emotional state.
- **Scene:** fast LiteRT and stronger TorchVision outputs are pixel classes, not individual instance segmentation. SmolVLM fixed local scene-description prompt produces a fallible generated caption.
- **Search:** L2-normalized DINOv2 CLS vectors, exact cosine ranking in browser memory, max 12 gallery objects. No persistent vector store or biometric identity matching.
- **Action:** 16 equal-sized frames sampled at about 15 fps, S3D model, top-five closed-set activity outputs; explicitly shorter than upstream 128-frame evaluation.
- **Performance:** separate held-out digit evaluation, training-only calibration, latency measurements, class-presence and qualitative smoke tests of pretrained models. Reports are read only from bounded local JSON files.

## HTTP endpoints

| Route | Input/output |
|---|---|
| GET /api/status | Model readiness, recorded reports, available digit engines |
| POST /api/predict | 56×56 grayscale uint8 pixels, optional engine |
| POST /api/number | 224×72 grayscale pixels |
| POST /api/explain | 56×56 pixels → Grad-CAM heatmap and digit |
| POST /api/detect | Base64 JPEG/PNG + threshold |
| POST /api/ocr | Base64 cropped single-line image |
| POST /api/motion | Base64 frame + pose/gesture mode + optional mask |
| POST /api/expression | Base64 consented frame + consent:true |
| POST /api/segment | Base64 image + fast or quality mode |
| POST /api/caption | Base64 scene image |
| POST /api/embed | Base64 object/scene image → normalized 384-vector |
| POST /api/action | Exactly 16 equal-sized bounded JPEG/PNG frames |

No public server, authenticated accounts, cloud upload, remote inference, or persistence of user media is configured.
