"""Local pose, hand gesture and optional foreground mask inference."""
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib, base64, io, math
from time import perf_counter
import numpy as np
from PIL import Image

ARTIFACTS=Path(__file__).resolve().parents[1]/"artifacts"
MODELS={
 "pose_landmarker_lite.task":("MediaPipe-PoseLandmarker-Lite","59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",5777746),
 "gesture_recognizer.task":("MediaPipe-GestureRecognizer","97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",8373440),
}
def valid(path,expected,size):
    return path.is_file() and path.stat().st_size==size and hashlib.sha256(path.read_bytes()).hexdigest()==expected
def prepared():
    return all(valid(ARTIFACTS/name,h,n) for name,(_,h,n) in MODELS.items())
def prepare():
    import truststore
    truststore.inject_into_ssl()
    ARTIFACTS.mkdir(exist_ok=True)
    for name,(repo,sha,size) in MODELS.items():
        path=ARTIFACTS/name
        if valid(path,sha,size):continue
        url=f"https://huggingface.co/litert-community/{repo}/resolve/main/{name}"
        print("Downloading",name,flush=True)
        with urlopen(Request(url,headers={"User-Agent":"VisionEdge/0.5"}),timeout=30) as r:
            blob=r.read(size+1)
        if len(blob)!=size or hashlib.sha256(blob).hexdigest()!=sha:raise ValueError(f"Unexpected checkpoint hash: {name}")
        tmp=path.with_suffix(".tmp");tmp.write_bytes(blob);tmp.replace(path)
    print("Verified pose and gesture model checksums.",flush=True)
def landmarks(points,visibility=False):
    result=[]
    for p in points:
        x,y=float(p.x),float(p.y)
        v=float(getattr(p,"visibility",1.0) or 0.0) if visibility else 1.0
        if not all(math.isfinite(q) for q in [x,y,v]):result.append(None);continue
        result.append([round(x,5),round(y,5),round(max(0,min(1,v)),4)])
    return result
def classification(items):
    if not items:return {"label":"Unknown","score":0.0}
    item=max(items,key=lambda q:q.score)
    score=float(item.score)
    if not math.isfinite(score):return {"label":"Unknown","score":0.0}
    return {"label":str(item.category_name or "Unknown"),"score":round(max(0,min(1,score)),5)}
class MotionLab:
    def __init__(self):
        import mediapipe as mp
        if not prepared():raise ValueError("Prepare verified models first.")
        self.mp=mp
        vision=mp.tasks.vision
        base=mp.tasks.BaseOptions
        self.pose=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base(model_asset_path=str(ARTIFACTS/"pose_landmarker_lite.task")),running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=True))
        self.gesture=vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(base_options=base(model_asset_path=str(ARTIFACTS/"gesture_recognizer.task")),running_mode=vision.RunningMode.IMAGE,num_hands=2))
    def analyze(self,image,mode="both",mask=False):
        if mode not in {"pose","gesture","both"}:raise ValueError("Unknown mode")
        start=perf_counter()
        sample=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(image.convert("RGB"),dtype=np.uint8))
        poses=[];hands=[];encoded_mask=None
        if mode in {"pose","both"}:
            p=self.pose.detect(sample)
            poses=[landmarks(points,True) for points in p.pose_landmarks]
            if mask and p.segmentation_masks:
                arr=np.nan_to_num(np.squeeze(p.segmentation_masks[0].numpy_view()),nan=0.0)
                if arr.ndim==2:
                    # Binary foreground mask, not instance or scene-wide semantic segmentation.
                    img=Image.fromarray(np.where(arr>=.5,255,0).astype(np.uint8))
                    img.thumbnail((256,256),Image.Resampling.NEAREST)
                    buf=io.BytesIO();img.save(buf,format="PNG")
                    encoded_mask=base64.b64encode(buf.getvalue()).decode("ascii")
        if mode in {"gesture","both"}:
            g=self.gesture.recognize(sample)
            for i,points in enumerate(g.hand_landmarks):
                gesture=classification(g.gestures[i] if i<len(g.gestures) else [])
                if gesture["score"]<.5 or gesture["label"]=="None":gesture={"label":"Unknown","score":gesture["score"]}
                handed=classification(g.handedness[i] if i<len(g.handedness) else [])
                hands.append({"landmarks":landmarks(points),"gesture":gesture,"handedness":handed})
        return {"poses":poses,"hands":hands,"foreground_mask":encoded_mask,"processing_ms":(perf_counter()-start)*1000,"mode":mode,"width":image.width,"height":image.height}
    def close(self):
        self.pose.close();self.gesture.close()
class LazyMotionLab:
    def __init__(self):self.inner=None
    def analyze(self,*args,**kwargs):
        if self.inner is None:self.inner=MotionLab()
        return self.inner.analyze(*args,**kwargs)
if __name__=="__main__":prepare()
