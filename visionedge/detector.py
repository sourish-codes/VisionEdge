"""CPU-first general object recognition via official pretrained SSDLite weights."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib
import io
import re
from time import perf_counter
import math
from PIL import Image,ImageOps
import torch

ARTIFACTS=Path(__file__).resolve().parents[1]/"artifacts"
WEIGHTS=ARTIFACTS/"ssdlite320_coco.pth"
MAX_IMAGE_BYTES=800_000
MAX_SIDE=1024

def _config():
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
    return SSDLite320_MobileNet_V3_Large_Weights.COCO_V1

def prepare_detector(path=WEIGHTS):
    config=_config()
    prefix=re.search(r"-([0-9a-f]{8,64})\.pth$",config.url)
    if prefix is None or not config.url.startswith("https://download.pytorch.org/models/"):
        raise ValueError("Unexpected upstream weights URL")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def valid(blob):return hashlib.sha256(blob).hexdigest().startswith(prefix.group(1))
    if path.is_file() and path.stat().st_size<32*1024*1024 and valid(path.read_bytes()):return path
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:pass
    print("Downloading official TorchVision SSDLite COCO weights",flush=True)
    with urlopen(Request(config.url,headers={"User-Agent":"VisionEdge/0.3"}),timeout=30) as response:
        body=response.read(32*1024*1024+1)
    if len(body)>32*1024*1024 or not valid(body):raise ValueError("Detector weights checksum mismatch")
    tmp=path.with_suffix(".tmp");tmp.write_bytes(body);tmp.replace(path)
    return path

def decode_image(body):
    if not isinstance(body,(bytes,bytearray)) or not 1<=len(body)<=MAX_IMAGE_BYTES:
        raise ValueError("Expected a bounded JPEG or PNG frame")
    with Image.open(io.BytesIO(body)) as source:
        if source.format not in {"JPEG","PNG"} or not 1<=source.width<=MAX_SIDE or not 1<=source.height<=MAX_SIDE:
            raise ValueError("Frame must be JPEG or PNG, at most 1024 pixels per side")
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")

class ObjectDetector:
    def __init__(self, path=WEIGHTS):
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large
        config=_config();self.categories=config.meta["categories"];self.transform=config.transforms()
        path=Path(path)
        prefix=re.search(r"-([0-9a-f]{8,64})\.pth$",config.url).group(1)
        if not path.is_file() or path.stat().st_size>32*1024*1024 or not hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix):
            raise ValueError("Prepare the verified detector weights first.")
        self.model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=len(self.categories))
        self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        self.model.eval()
    @torch.inference_mode()
    def detect(self, image, threshold=.45):
        if not 0.1<=threshold<=.95:raise ValueError("Threshold must be between 0.1 and 0.95")
        w,h=image.size
        start=perf_counter();sample=self.transform(image)
        result=self.model([sample])[0]
        detections=[]
        for box,label,score in zip(result["boxes"],result["labels"],result["scores"]):
            score=float(score);label=int(label)
            if score<threshold or label<=0 or label>=len(self.categories):continue
            name=self.categories[label]
            if name=="N/A":continue
            x1,y1,x2,y2=[float(v) for v in box]
            box=[max(0,min(1,x1/w)),max(0,min(1,y1/h)),max(0,min(1,x2/w)),max(0,min(1,y2/h))]
            if not all(math.isfinite(v) for v in box+[score]) or box[2]<=box[0] or box[3]<=box[1]:continue
            detections.append({"label":name,"score":score,"box":box})
        detections.sort(key=lambda x:-x["score"])
        return {"detections":detections[:50],"width":w,"height":h,"processing_ms":(perf_counter()-start)*1000,"model":"SSDLite320 MobileNetV3 Large · COCO V1"}
