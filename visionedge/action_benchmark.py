"""Functional test of the clip-classification pipeline on a public TorchVision sample."""
import io,json,statistics,tempfile
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
import cv2,torch,truststore
from .video_action import VideoActionLab,ARTIFACTS
SOURCE="https://raw.githubusercontent.com/pytorch/vision/main/test/assets/videos/WUzgd7C1pWA.mp4"
def decode_clip(path,start=0):
    video=cv2.VideoCapture(str(path))
    if not video.isOpened():raise ValueError("Could not decode sample video")
    try:
        fps=float(video.get(cv2.CAP_PROP_FPS));count=int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps<=0 or count<16:raise ValueError("Invalid sample clip")
        frames=[]
        for i in range(16):
            idx=min(count-1,round((start+i/15)*fps));video.set(cv2.CAP_PROP_POS_FRAMES,idx)
            success,frame=video.read()
            if not success:raise ValueError("Could not decode sample frame")
            im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));im.thumbnail((256,256));frames.append(im)
        return frames
    finally:video.release()
def main():
    truststore.inject_into_ssl();torch.set_num_threads(2)
    with urlopen(SOURCE,timeout=20) as r:raw=r.read(10_000_001)
    assert len(raw)<=10_000_000
    with tempfile.TemporaryDirectory(prefix="visionedge-action-") as temp:
        path=Path(temp)/"example.mp4";path.write_bytes(raw)
        frames=decode_clip(path)
        lab=VideoActionLab()
        result=lab.predict(frames);assert len(result["predictions"])==5 and all(0<=x["score"]<=1 for x in result["predictions"])
        times=[lab.predict(frames)["processing_ms"] for _ in range(3)]
        report={"scope":"One public TorchVision tutorial video, sampled at 15 FPS over one second. Outputs and latency checked; no independent action accuracy labels or production throughput.","source":SOURCE,"frames":16,"sample_fps":15,"predictions":result["predictions"],"median_ms":statistics.median(times),"timed_clips":len(times)}
        (ARTIFACTS/"action-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
