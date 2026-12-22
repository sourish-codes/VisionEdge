# Interview guide

## Core explanations

1. **Why CNN instead of a dense classifier?** Convolution shares spatial weights, pools features and learns local stroke patterns. Explain the two conv/pooling blocks, train/validation split, cross entropy, and why a 10,000-example held-out test is different from a curated demo.
2. **Why number segmentation can fail?** Horizontal projections assume separated strokes. Touching digits, rotation and unfamiliar writing can defeat the segmentation or classifier. Discuss character error rate versus exact sequence match.
3. **What did you learn from runtime optimization?** ONNX FP32 preserved every prediction in the test and improved median latency 5.4× on one CPU. Calibrated INT8 saved 70.8% of file size but was slower than FP32 ONNX and lost 0.18 percentage points of accuracy. Explain calibration split, QDQ, fixed batch-one and comparable latency measurements.
4. **What does Grad-CAM actually show?** Gradients of the score with respect to a convolutional feature map provide a coarse activation-weighted heatmap. It is neither causal proof nor confidence.
5. **How is tracking different from detection?** Detection returns frame-local boxes; tracking associates same-class boxes by intersection over union and expires missed tracks. The simple tracker allows ID switches, so session count is approximate.
6. **Why compare segmenters?** Tiny model incorrectly called a dog a cat; the stronger MobileNetV3 DeepLab produced the expected category on all three examples but ran more slowly. This is class presence, not pixel accuracy; next use pixel labels and compute mIoU.
7. **How is a VLM different from a detector?** The visual encoder conditions a language model to generate text. That can describe scenes, but it may hallucinate, and CPU generation is slow.
8. **How does visual search work?** DINOv2 yields a 384-dimensional CLS feature; L2 normalization and cosine similarity permit exact nearest-neighbor search over a temporary small gallery. Discuss scaling to approximate nearest neighbor indices and evaluation on independent relevance labels.
9. **How does action recognition use time?** S3D separates spatiotemporal convolution operations and classifies a sampled sequence, rather than a single frame. The model is closed-set; short clips and domain shifts can mislead.
10. **How did you protect privacy?** A loopback-only server, bounded payloads, Host/Origin checks, user-initiated camera, facial consent, ephemeral local gallery and no identity or original-media retention. No cloud inference. Explain why expression and emotion are not interchangeable.

## What I would improve next

Evaluate OCR with a properly licensed independent handwriting dataset, segmentation with pixel-level ground truth, visual search with retrieval relevance labels, and actions with held-out labeled clips. Optimize the VLM's CPU latency, measure memory and concurrency, and extend UI end-to-end testing. A production deployment would require auth, TLS, rate limiting, robust model isolation and privacy review.
