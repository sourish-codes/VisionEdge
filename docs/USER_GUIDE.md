# VisionEdge AI — User Guide

Open the local website and use the **How to use** shortcut in the lower-right corner, or visit http://127.0.0.1:8001/guide. Follow the README for first-time setup.

1. Choose a lab from Workspace.
2. Draw or upload an input; camera is opt-in where supported.
3. Inspect the output and limitations. Use Evaluation for measured benchmarks.

## Digit Lab

Draw a single dark, centered digit (0–9) in the canvas. Select an available inference runtime and click Recognize digit. Inspect the predicted digit and ranked scores. Use Explain current drawing to see the coarse Grad-CAM heatmap.

**Limitations:** The model was trained on MNIST. Multiple digits, unusual handwriting, or messy photos can be misclassified; a high score is not calibrated certainty.

## Number Lab

Draw a single row of separated digits, or use Upload image to select a clear number image. Click Recognize number. Inspect the extracted digits in order; click a digit chip for its individual prediction.

**Limitations:** Leave clear spaces between characters and avoid touching or stacked digits. The 91% exact benchmark used synthetic separated digits, not arbitrary paper handwriting.

## Object Lab

Choose Image or Video, or optionally Start camera. Click Analyze source. Inspect labeled boxes, counts, and short-lived track IDs. Set a confidence threshold and sample rate as needed; click Stop when finished.

**Limitations:** Recognizes supported common object classes, not every possible object. Counts and tracking IDs are approximate; occlusion and re-entry can create new tracks. Camera activation is optional.

## Text Lab

Write one line of English handwriting in the canvas, or use Upload image for a clear single-line image. Click Recognize text and inspect the editable transcription.

**Limitations:** TrOCR is intended for one English line, not document layout, arbitrary scripts, or guaranteed perfect transcription. Check spelling, punctuation and spacing manually.

## Motion Lab

Choose Image or Video, or optionally Start camera. Select the analysis mode, then Analyze source. Inspect body landmarks or hand gestures; optionally enable the person foreground mask. Use Stop when done.

**Limitations:** Landmarks, mask and static gesture estimates may be incomplete or incorrect with occlusion, unusual poses or poor lighting. They are not medical or identity assessments.

## Expression Lab

Use media you have permission to analyze. Check the consent box, choose Image or Video, or explicitly Enable camera. Click Analyze frame. Inspect visible expression cue scores; Stop & clear removes the session input.

**Limitations:** The model estimates visible facial movements only. It does not know the person’s real feelings, intent, identity or mental state. Do not use it to judge people.

## Scene Lab

Upload an image. Choose Fast or Quality if available, and click Segment image; adjust Mask opacity to inspect regions and pixel coverage. Click Describe scene for a locally generated caption.

**Limitations:** Masks cover the supported foreground categories and background, not individual instances. Captions can be wrong or incomplete and may take tens of seconds on CPU.

## Visual Search

Choose a query image, then use Add gallery to select up to 12 object or scene photos. Click Find similarities and inspect the ranked gallery. Clear all removes the session gallery.

**Limitations:** Cosine similarity compares visual embeddings, not identity or a probability. This lab is not for face matching or biometric identification.

## Video Action

Upload a video at least 1.1 seconds long. Set the Clip start slider to a moment of interest. Click Recognize action to inspect five ranked activities from a 16-frame sample. Clear resets the input.

**Limitations:** Predictions are from a short clip and the model’s supported activity categories; unrelated inputs may still receive candidates. Audio is not used. Do not infer intent or behavior beyond the clip.

## Privacy and setup

VisionEdge runs models locally. Use media you have permission to analyze. The model scores are not guarantees; the project is a research workbench, not a decision-making service. See the [README](../README.md) for setup and [model notes](MODELS.md) for evaluation limitations.
