"""Quality segmentation baseline using official TorchVision weights."""
import base64,hashlib,io,re
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen,Request
import numpy as np
from PIL import Image
import torch
from .scene import ARTIFACTS,LABELS,PALETTE,regions
WEIGHTS=ARTIFACTS/"deeplab_mobilenet.pth"
def config():
    from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights
    return DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
def valid():
    if not WEIGHTS.is_file() or WEIGHTS.stat().st_size>64*1024*1024:return False
    return WEIGHTS.stat().st_size==44356159 and hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()=="fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70"
def prepare():
    import truststore,time
    truststore.inject_into_ssl()
    if valid():return
    url=config().url
    if not url.startswith("https://download.pytorch.org/models/"):raise ValueError("Unexpected weights URL")
    size=44356159;tmp=WEIGHTS.with_suffix(".part")
    WEIGHTS.parent.mkdir(exist_ok=True)
    offset=tmp.stat().st_size if tmp.exists() else 0
    if offset>size:raise ValueError("Unexpected partial file size")
    while offset<size:
        end=min(size-1,offset+4*1024*1024-1)
        for attempt in range(3):
            try:
                with urlopen(Request(url,headers={"Range":f"bytes={offset}-{end}","User-Agent":"VisionEdge/0.7"}),timeout=25) as r:
                    if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {offset}-{end}/{size}":raise ValueError("Invalid content range")
                    chunk=r.read(end-offset+2)
                if len(chunk)!=end-offset+1:raise ValueError("Incomplete download chunk")
                break
            except (OSError,ValueError):
                if attempt==2:raise
                time.sleep(1)
        with tmp.open("ab") as f:f.write(chunk)
        offset+=len(chunk);print(offset,"/",size,flush=True)
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!="fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70":raise ValueError("Quality model checksum mismatch")
    tmp.replace(WEIGHTS)
    print("TorchVision model verified.",flush=True)
class QualitySegmenter:
    def __init__(self):
        from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
        if not valid():raise ValueError("Prepare quality model first.")
        self.transform=config().transforms()
        cats=list(config().meta["categories"]);names={"__background__":"background","diningtable":"dining table","pottedplant":"potted plant","tvmonitor":"tv"};cats=[names.get(c,c) for c in cats]
        if cats!=list(LABELS):raise ValueError("Unexpected category mapping")
        self.model=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=len(LABELS),aux_loss=True)
        self.model.load_state_dict(torch.load(WEIGHTS,map_location="cpu",weights_only=True),strict=True);self.model.eval()
    @torch.inference_mode()
    def segment(self,image):
        start=perf_counter()
        result=self.model(self.transform(image)[None])["out"]
        mask=result.argmax(1)[0].to(torch.uint8).cpu().numpy()
        mask=np.asarray(Image.fromarray(mask).resize(image.size,Image.Resampling.NEAREST))
        rows=regions(mask);palette=np.array([list(bytes.fromhex(c[1:])) for c in PALETTE],dtype=np.uint8)
        colored=Image.fromarray(palette[mask]);colored.thumbnail((512,512),Image.Resampling.NEAREST)
        buf=io.BytesIO();colored.save(buf,format="PNG")
        return {"regions":rows,"color_mask":base64.b64encode(buf.getvalue()).decode("ascii"),"mask_width":colored.width,"mask_height":colored.height,"processing_ms":(perf_counter()-start)*1000,"model":"TorchVision DeepLabV3 MobileNetV3 Large"}
class LazyQualitySegmenter:
    def __init__(self):self.inner=None
    def segment(self,image):
        if self.inner is None:self.inner=QualitySegmenter()
        return self.inner.segment(image)
if __name__=="__main__":prepare()
