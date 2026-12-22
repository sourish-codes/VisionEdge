"""Functional smoke test of public MediaPipe examples; no new accuracy claims."""
import io,json,statistics
from urllib.request import Request,urlopen
from PIL import Image
import truststore
from .motion import MotionLab,ARTIFACTS
SOURCES={"pose":"https://storage.googleapis.com/mediapipe-assets/pose.jpg","gesture":"https://storage.googleapis.com/mediapipe-assets/thumb_up.jpg"}
def get_image(url):
    with urlopen(Request(url,headers={"User-Agent":"VisionEdge/0.5"}),timeout=15) as r:
        raw=r.read(4_000_001)
    if len(raw)>4_000_000:raise ValueError("Unexpected example size")
    image=Image.open(io.BytesIO(raw)).convert("RGB");image.thumbnail((640,640))
    return image
def main():
    truststore.inject_into_ssl()
    lab=MotionLab()
    try:
        samples=[];timings=[]
        for mode,url in SOURCES.items():
            im=get_image(url)
            result=lab.analyze(im,mode,mask=(mode=="pose"))
            entry={"mode":mode,"source":url,"poses":len(result["poses"]),"pose_points":[len(p) for p in result["poses"]],"hands":len(result["hands"]),"hand_points":[len(h["landmarks"]) for h in result["hands"]],"gestures":[h["gesture"] for h in result["hands"]],"mask":bool(result["foreground_mask"])}
            if mode=="pose":assert entry["poses"] and entry["pose_points"]==[33] and entry["mask"]
            else:assert entry["hands"] and any(g["label"]=="Thumb_Up" for g in entry["gestures"])
            print(entry,flush=True);samples.append(entry)
            for _ in range(10):timings.append({"mode":mode,"ms":lab.analyze(im,mode,mask=(mode=="pose"))["processing_ms"]})
        blank=lab.analyze(Image.new("RGB",(320,240),"white"),"both",mask=True)
        assert not blank["poses"] and not blank["hands"] and blank["foreground_mask"] is None
        report={"scope":"Two public example images plus blank negative; model-only warm CPU checks, no generalization or FPS claim.","samples":samples,"blank_negative_passed":True,"timings":{m:{"median_ms":statistics.median(x["ms"] for x in timings if x["mode"]==m),"n":10} for m in SOURCES}}
        (ARTIFACTS/"motion-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2),flush=True)
    finally:lab.close()
if __name__=="__main__":main()
