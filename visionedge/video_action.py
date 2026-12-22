"""Local 16-frame video action classification; no identity or surveillance."""
from pathlib import Path
from time import perf_counter,sleep
from urllib.request import urlopen,Request
import hashlib
import numpy as np
import torch
ARTIFACTS=Path(__file__).resolve().parents[1]/"artifacts"
PATH=ARTIFACTS/"s3d.pth"
SIZE=33524997
SHA="d76dad2f4b2a6701ad7f64e85b294b2d1989f1ea0d3f8b240446ed2152850bbb"
def config():
    from torchvision.models.video import S3D_Weights
    return S3D_Weights.KINETICS400_V1
def prepared():
    return PATH.is_file() and PATH.stat().st_size==SIZE and hashlib.sha256(PATH.read_bytes()).hexdigest()==SHA
def prepare():
    if prepared():return
    import truststore
    truststore.inject_into_ssl()
    url=config().url
    if url!="https://download.pytorch.org/models/s3d-d76dad2f.pth":raise ValueError("Unexpected checkpoint source")
    PATH.parent.mkdir(exist_ok=True);tmp=PATH.with_suffix(".part");offset=tmp.stat().st_size if tmp.exists() else 0
    if offset>SIZE:raise ValueError("Invalid partial file")
    while offset<SIZE:
        end=min(SIZE-1,offset+4*1024*1024-1)
        for attempt in range(3):
            try:
                with urlopen(Request(url,headers={"Range":f"bytes={offset}-{end}","User-Agent":"VisionEdge/0.9"}),timeout=25) as r:
                    if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {offset}-{end}/{SIZE}":raise ValueError("Invalid range")
                    blob=r.read(end-offset+2)
                if len(blob)!=end-offset+1:raise ValueError("Incomplete download chunk")
                break
            except (OSError,ValueError):
                if attempt==2:raise
                sleep(1)
        with tmp.open("ab") as f:f.write(blob)
        offset+=len(blob);print(offset,"/",SIZE,flush=True)
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA:raise ValueError("Unexpected checkpoint hash")
    tmp.replace(PATH);print("Video model checksum verified.",flush=True)
def validate_clip(frames):
    if len(frames)!=16:raise ValueError("Expected exactly sixteen RGB frames.")
    size=frames[0].size
    if not 1<=size[0]<=256 or not 1<=size[1]<=256 or any(frame.size!=size for frame in frames):raise ValueError("Inconsistent or oversized frames.")
    return size
class VideoActionLab:
    def __init__(self):
        from torchvision.models.video import s3d
        if not prepared():raise ValueError("Prepare verified action model first.")
        w=config();self.labels=w.meta["categories"];self.transform=w.transforms()
        self.model=s3d(weights=None,num_classes=len(self.labels))
        self.model.load_state_dict(torch.load(PATH,map_location="cpu",weights_only=True),strict=True)
        self.model.eval()
    @torch.inference_mode()
    def predict(self,frames):
        validate_clip(frames);start=perf_counter()
        x=torch.from_numpy(np.stack([np.asarray(im.convert("RGB"),dtype=np.uint8) for im in frames])).permute(0,3,1,2)
        logits=self.model(self.transform(x).unsqueeze(0))[0]
        scores=torch.softmax(logits,dim=0)
        if not torch.isfinite(scores).all():raise ValueError("Nonfinite action scores")
        top=torch.topk(scores,5)
        result=[{"label":self.labels[int(i)],"score":float(v)} for v,i in zip(top.values,top.indices)]
        return {"predictions":result,"processing_ms":(perf_counter()-start)*1000,"frames":16,"model":"TorchVision S3D · Kinetics-400","scope":"One short sampled clip; not persistent tracking or inference of a person's intent."}
class LazyVideoAction:
    def __init__(self):self.inner=None
    def predict(self,frames):
        if self.inner is None:self.inner=VideoActionLab()
        return self.inner.predict(frames)
if __name__=="__main__":prepare()
