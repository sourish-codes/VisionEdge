"""Local single-line handwriting recognition with Microsoft's TrOCR checkpoint."""
from pathlib import Path
from time import perf_counter
from threading import Lock
from PIL import Image, ImageOps
import torch

MODEL_ID = "microsoft/trocr-small-handwritten"
REVISION = "959398e1e35ce99c83e60f83b35c1187d4508a0b"
MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "trocr-small"
FILES = ("config.json", "generation_config.json", "model.safetensors",
         "preprocessor_config.json", "sentencepiece.bpe.model",
         "special_tokens_map.json", "tokenizer_config.json")

def prepared(path=MODEL_DIR):
    return all((Path(path) / name).is_file() for name in FILES)

def prepare(path=MODEL_DIR):
    import truststore
    truststore.inject_into_ssl()
    from huggingface_hub import snapshot_download
    path = Path(path)
    print("Downloading pinned TrOCR model (safe tensors only, about 246 MB)...", flush=True)
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=path,
                      allow_patterns=list(FILES), token=False, max_workers=2)
    if not prepared(path):
        raise RuntimeError("Incomplete OCR checkpoint")
    return path

def preprocess_line(image):
    rgb = image.convert("RGB")
    if rgb.width < 16 or rgb.height < 8:
        raise ValueError("Select a readable text line.")
    gray = ImageOps.grayscale(rgb)
    lo, hi = gray.getextrema()
    if hi - lo < 35:
        raise ValueError("No readable ink contrast found.")
    # Preserve the supplied line; no automatic page or column segmentation.
    return rgb

class HandwritingOCR:
    def __init__(self, path=MODEL_DIR):
        if not prepared(path):
            raise ValueError("Prepare the handwritten text model first.")
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.processor = TrOCRProcessor.from_pretrained(str(path), local_files_only=True)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True)
        self.model.eval()
        self.lock = Lock()

    @torch.inference_mode()
    def recognize(self, image):
        line = preprocess_line(image)
        with self.lock:
            start = perf_counter()
            pixels = self.processor(images=line, return_tensors="pt").pixel_values
            ids = self.model.generate(pixels, max_new_tokens=96, num_beams=1,
                                      do_sample=False)
            text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            ms = (perf_counter() - start) * 1000
        return {"text": text, "processing_ms": ms, "model": MODEL_ID,
                "scope": "single handwritten English text line"}

class LazyHandwritingOCR:
    def __init__(self):
        self.inner = None

    def recognize(self, image):
        if self.inner is None:
            self.inner = HandwritingOCR()
        return self.inner.recognize(image)

if __name__ == "__main__":
    print(prepare())
