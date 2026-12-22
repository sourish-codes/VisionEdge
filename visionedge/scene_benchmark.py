"""Scene functional and latency checks with public example images."""
import io,json,statistics
from urllib.request import urlopen
from PIL import Image
import truststore,torch
from .scene import SceneSegmenter,SceneCaptioner,caption_ready,ARTIFACTS
from .quality_segmenter import QualitySegmenter,valid
SOURCES=[("dog1","dog","https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog1.jpg"),("dog2","dog","https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg"),("person","person","https://storage.googleapis.com/mediapipe-assets/pose.jpg")]
def get_image(url):
    with urlopen(url,timeout=15) as r:raw=r.read(4_000_001)
    assert len(raw)<=4_000_000
    image=Image.open(io.BytesIO(raw)).convert("RGB");image.thumbnail((640,640));return image
def check_model(model,inputs):
    examples=[];timings=[]
    for name,label,url,im in inputs:
        result=model.segment(im);labels=[r["label"] for r in result["regions"]]
        assert result["color_mask"] and abs(sum(r["coverage"] for r in result["regions"])-1)<1e-6
        examples.append({"name":name,"source":url,"expected_class":label,"predicted_classes":labels,"expected_present":label in labels})
        for _ in range(4):timings.append(model.segment(im)["processing_ms"])
    return {"examples":examples,"expected_class_hits":sum(x["expected_present"] for x in examples),"timed_frames":len(timings),"median_ms":statistics.median(timings)}
def main():
    truststore.inject_into_ssl();torch.set_num_threads(2)
    inputs=[(n,l,u,get_image(u)) for n,l,u in SOURCES]
    lite=SceneSegmenter()
    try:fast=check_model(lite,inputs)
    finally:lite.close()
    report={"scope":"Three public images with known object classes; class presence and mask coverage checks only, not pixel accuracy or mIoU. Caption is a qualitative check.","segmentation_labels":fast["examples"][0]["predicted_classes"],"segmentation_median_ms":fast["median_ms"],"fast":fast,"quality":None,"caption_ms":None,"caption":None}
    if valid():
        quality=check_model(QualitySegmenter(),inputs);report["quality"]=quality
    out=ARTIFACTS/"scene-report.json"
    out.write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2),flush=True)
    if caption_ready():
        caption=SceneCaptioner().describe(inputs[0][3]);assert caption["caption"]
        report["caption"]=caption["caption"];report["caption_ms"]=caption["processing_ms"];out.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("Caption:",caption,flush=True)
if __name__=="__main__":main()
