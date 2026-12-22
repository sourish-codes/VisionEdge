"""Small near-duplicate retrieval check, not a large independent benchmark."""
import json,io,statistics
from urllib.request import urlopen
from PIL import Image,ImageEnhance
import truststore,torch
from .visual_search import VisualSearch,cosine,ARTIFACTS
SOURCES={"dog1":"https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog1.jpg","dog2":"https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg","cat":"https://storage.googleapis.com/mediapipe-assets/cat.jpg"}
def fetch(url):
    with urlopen(url,timeout=15) as r:raw=r.read(4_000_001)
    assert len(raw)<=4_000_000
    im=Image.open(io.BytesIO(raw)).convert("RGB");im.thumbnail((640,640));return im
def main():
    truststore.inject_into_ssl();torch.set_num_threads(2);model=VisualSearch()
    bank={k:fetch(u) for k,u in SOURCES.items()};vectors={k:model.embed(im)["embedding"] for k,im in bank.items()}
    rows=[];times=[]
    for name,im in bank.items():
        width,height=im.size;query=ImageEnhance.Contrast(im.crop((int(width*.04),int(height*.04),int(width*.96),int(height*.96)))).enhance(.9)
        result=model.embed(query);rank=sorted([{"name":k,"cosine":cosine(result["embedding"],v)} for k,v in vectors.items()],key=lambda x:-x["cosine"])
        rows.append({"query":name,"expected":name,"rank":[r["name"] for r in rank].index(name)+1,"ranked":rank})
        times.append(result["processing_ms"])
    report={"scope":"Three transformed versions of public object photos searched against their three original images; near-duplicate functional check only, not an independent retrieval benchmark.","gallery_size":len(bank),"queries":len(rows),"top1":sum(r["rank"]==1 for r in rows),"mrr":statistics.mean(1/r["rank"] for r in rows),"median_embedding_ms":statistics.median(times),"dimensions":384,"sources":SOURCES,"examples":rows}
    (ARTIFACTS/"visual-search-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
