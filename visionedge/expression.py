"""Consent-based visible facial movement cues, never emotion or identity inference."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,math
from time import perf_counter
import numpy as np
ARTIFACTS=Path(__file__).resolve().parents[1]/"artifacts"
MODEL=ARTIFACTS/"face_landmarker.task"
SHA="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
SIZE=3758596
URL="https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task"
def prepared():
    return MODEL.is_file() and MODEL.stat().st_size==SIZE and hashlib.sha256(MODEL.read_bytes()).hexdigest()==SHA
def prepare():
    import truststore
    truststore.inject_into_ssl()
    if prepared():return
    with urlopen(Request(URL,headers={"User-Agent":"VisionEdge/0.6"}),timeout=30) as r:blob=r.read(SIZE+1)
    if len(blob)!=SIZE or hashlib.sha256(blob).hexdigest()!=SHA:raise ValueError("Unexpected face model checksum")
    MODEL.parent.mkdir(exist_ok=True);tmp=MODEL.with_suffix(".tmp");tmp.write_bytes(blob);tmp.replace(MODEL)
    print("Face model verified.",flush=True)
CUES={
 "Smile-like mouth movement":("mouthSmileLeft","mouthSmileRight"),
 "Brow contraction":("browDownLeft","browDownRight"),
 "Raised eyebrows":("browInnerUp","browOuterUpLeft","browOuterUpRight"),
 "Open jaw":("jawOpen",),
 "Closed eyes":("eyeBlinkLeft","eyeBlinkRight"),
 "Puckered lips":("mouthPucker",),
}
def visible_cues(coefficients):
    def score(key):
        value=coefficients.get(key,0.0)
        return max(0,min(1,value)) if isinstance(value,(int,float)) and math.isfinite(value) else 0.0
    return sorted([{"label":label,"score":round(sum(score(k) for k in keys)/len(keys),4)} for label,keys in CUES.items()],key=lambda x:-x["score"])
class ExpressionLab:
    def __init__(self):
        if not prepared():raise ValueError("Prepare verified facial expression model first.")
        import mediapipe as mp
        self.mp=mp;vision=mp.tasks.vision
        self.runner=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=True))
    def analyze(self,image):
        start=perf_counter()
        sample=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(image.convert("RGB"),dtype=np.uint8))
        result=self.runner.detect(sample)
        # No coordinates, facial mesh, embeddings, tracking IDs or identity are exposed.
        found=bool(result.face_blendshapes)
        values={x.category_name:float(x.score) for x in result.face_blendshapes[0]} if found else {}
        cues=visible_cues(values) if found else []
        active=[c["label"] for c in cues if c["score"]>=.45]
        return {"face_detected":found,"cues":cues,"visible_labels":active,"processing_ms":(perf_counter()-start)*1000,"scope":"Visible muscle movement only; heuristic grouping of blendshape coefficients, not emotion probabilities."}
    def close(self):self.runner.close()
class LazyExpressionLab:
    def __init__(self):self.inner=None
    def analyze(self,image):
        if self.inner is None:self.inner=ExpressionLab()
        return self.inner.analyze(image)
if __name__=="__main__":prepare()
