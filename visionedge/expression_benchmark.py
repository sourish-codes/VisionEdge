"""Face movement functional checks on official public sample; not emotion accuracy."""
import io,json,statistics
from urllib.request import urlopen
from PIL import Image
import truststore
from .expression import ExpressionLab,ARTIFACTS
SOURCE="https://storage.googleapis.com/mediapipe-assets/business-person.png"
def main():
    truststore.inject_into_ssl()
    with urlopen(SOURCE,timeout=15) as r:raw=r.read(4_000_001)
    assert len(raw)<=4_000_000
    image=Image.open(io.BytesIO(raw)).convert("RGB");image.thumbnail((640,640))
    lab=ExpressionLab()
    try:
        result=lab.analyze(image)
        assert result["face_detected"] and len(result["cues"])==6
        assert all(0<=c["score"]<=1 for c in result["cues"])
        assert "face_landmarks" not in result
        blank=lab.analyze(Image.new("RGB",(320,240),"white"))
        assert not blank["face_detected"] and not blank["cues"]
        times=[lab.analyze(image)["processing_ms"] for _ in range(10)]
        report={"scope":"One public demo photo and a blank negative, no expression classification accuracy or mental-state claim.","source":SOURCE,"visible_cues":result["cues"],"labels":result["visible_labels"],"blank_negative_passed":True,"median_ms":statistics.median(times),"timed_frames":len(times)}
        (ARTIFACTS/"expression-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2),flush=True)
    finally:lab.close()
if __name__=="__main__":main()
