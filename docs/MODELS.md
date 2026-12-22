# Model provenance and limits

| Artifact | Upstream documentation |
|---|---|
| Original DigitCNN | MNIST: https://yann.lecun.com/exdb/mnist/ and official reference checksums https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py |
| SSDLite320 COCO | https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html |
| TrOCR small handwritten | https://huggingface.co/microsoft/trocr-small-handwritten (pinned 959398e1e35ce99c83e60f83b35c1187d4508a0b; IAM fine-tuned, unclear downstream commercial rights, research use only) |
| Pose Lite and Gestures | https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite and https://huggingface.co/litert-community/MediaPipe-GestureRecognizer |
| Face Landmarker | https://huggingface.co/litert-community/MediaPipe-FaceLandmarker |
| DeepLab Lite | https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-DeepLab-V3 |
| DeepLab quality | https://docs.pytorch.org/vision/main/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html |
| SmolVLM | https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct (pinned d039ab0d4b9311b617e8ffec1d06c8464364aeb3) |
| DINOv2 | https://huggingface.co/facebook/dinov2-small (pinned ed25f3a31f01632728cabb09d1542f84ab7b0056) |
| S3D | https://docs.pytorch.org/vision/main/models/generated/torchvision.models.video.s3d.html |

Official MediaPipe model cards and HF DINOv2/SmolVLM cards list Apache-2.0. TorchVision code is provided under its upstream terms; verify pretrained model/dataset rights separately. No original pretrained weights, raw datasets or sample clips are included in the source archive. The old MC3-18 checkpoint required unsafe legacy pickle loading in the installed PyTorch; it was not used and S3D was chosen for weights-only compatibility.

The public smoke fixtures are named in benchmark reports: official MediaPipe example images, TorchVision gallery dog images and one public tutorial video. The OCR smoke uses the local Segoe Script font, not a claim about real handwriting. TrOCR has a known single-line limitation. Visual search is near-duplicate test only. Segmentation class-presence is not pixel-level IoU. Facial movement labels do not measure emotions; user permission is required and no face coordinates or identity are returned. The action model has 400 classes, but deployment uses shorter clips than the upstream benchmark and cannot reject all out-of-distribution inputs.

For any future commercial deployment, review the source and model/data license terms independently. Model weights and datasets remain local.
