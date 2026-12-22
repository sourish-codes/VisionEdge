"""Measure local latency on official TorchVision example images; not an mAP assessment."""
from pathlib import Path
from urllib.request import urlopen,Request
import json,hashlib
import numpy as np
from PIL import Image
import io
import torch,torchvision
from .detector import prepare_detector,ObjectDetector,ARTIFACTS,WEIGHTS

SAMPLES=("dog1.jpg","dog2.jpg")
SOURCE="https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/"
def benchmark():
    torch.set_num_threads(2)
    prepare_detector()
    detector=ObjectDetector()
    import truststore
    truststore.inject_into_ssl()
    samples=[]
    for name in SAMPLES:
        with urlopen(Request(SOURCE+name,headers={"User-Agent":"VisionEdge/0.3"}),timeout=20) as r:
            blob=r.read(8*1024*1024+1)
        if len(blob)>8*1024*1024:raise ValueError("Example too large")
        with Image.open(io.BytesIO(blob)) as im:
            image=im.convert("RGB")
            image.thumbnail((640,640))
        samples.append((name,image))
    for _,image in samples:detector.detect(image)
    records=[];timings=[]
    for name,image in samples:
        for _ in range(10):
            result=detector.detect(image)
            timings.append(result["processing_ms"])
        records.append({"sample":name,"labels":[d["label"] for d in result["detections"]],"detections":len(result["detections"])})
    report={"model":"SSDLite320 MobileNetV3 Large COCO V1","device":"CPU","threads":torch.get_num_threads(),
       "torch":torch.__version__,"torchvision":torchvision.__version__,
       "upstream_coco_box_map":21.3,"upstream_metric_scope":"Published TorchVision COCO box mAP; not evaluated locally.",
       "source":SOURCE,"samples":records,"timed_frames":len(timings),"threshold":.45,
       "p50_ms":float(np.percentile(timings,50)),"p95_ms":float(np.percentile(timings,95)),
       "scope":"Two official TorchVision example images, 10 repeats each; transforms, model and postprocessing, no HTTP or decoding. Demo latency only.",
       "weights_sha256":hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}
    temp=ARTIFACTS/"detector-report.tmp";temp.write_text(json.dumps(report,indent=2),encoding="utf-8");temp.replace(ARTIFACTS/"detector-report.json")
    print(json.dumps(report,indent=2),flush=True)
    return report
if __name__=="__main__":benchmark()
