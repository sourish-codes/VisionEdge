"""Small reproducible functional OCR check; not a handwriting benchmark."""
import argparse,json,statistics,os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import torch
from .ocr import HandwritingOCR,MODEL_ID,REVISION,MODEL_DIR

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow=[i]
        for j,y in enumerate(b,1):
            nextrow.append(min(row[j]+1,nextrow[-1]+1,row[j-1]+(x!=y)))
        row=nextrow
    return row[-1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font",default=str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"segoesc.ttf"))
    a=p.parse_args()
    torch.set_num_threads(2)
    model=HandwritingOCR()
    font=ImageFont.truetype(a.font,46)
    examples=[]
    for expected in ("The quick brown fox","Hello world","VisionEdge"):
        im=Image.new("RGB",(650,95),"white")
        ImageDraw.Draw(im).text((12,10),expected,font=font,fill="black")
        result=model.recognize(im)
        examples.append({"expected":expected,"predicted":result["text"],"processing_ms":result["processing_ms"],"character_edits":distance(expected,result["text"])})
    report={"model":MODEL_ID,"revision":REVISION,"device":"cpu","threads":2,"scope":"Three rendered cursive font examples only, not independent handwriting or generalization evidence. Includes preprocessing and generation, excludes model initialization and HTTP.","font":Path(a.font).name,"examples":examples,"median_processing_ms":statistics.median(e["processing_ms"] for e in examples),"exact_matches":sum(e["expected"]==e["predicted"] for e in examples),"character_error_rate":sum(e["character_edits"] for e in examples)/sum(len(e["expected"]) for e in examples)}
    output=MODEL_DIR.parent/"ocr-smoke-report.json"
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
