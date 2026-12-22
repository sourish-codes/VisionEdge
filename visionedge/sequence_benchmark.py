"""A fixed, synthetic separated-number benchmark derived from held-out MNIST."""
import json
import hashlib
import time
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .data import load_split, prepare
from .server import ARTIFACTS
from .model import load_model
from .sequence import recognize_number, WIDTH, HEIGHT

SEED=2026

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def make_sequence(dataset,indices,rng):
    # Each digit is drawn from the official test partition, resized independently.
    # Random gaps and vertical placement are known synthetic perturbations, not photos.
    patches=[];labels=[]
    for index in indices:
        tensor,label=dataset[index]
        raw=(tensor.squeeze().numpy()*255).astype(np.uint8)
        yy,xx=np.nonzero(raw>=35)
        patch=raw[yy.min():yy.max()+1,xx.min():xx.max()+1]
        h,w=patch.shape
        scale=rng.randint(24,34)/max(h,w)
        patch=np.asarray(Image.fromarray(patch).resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS))
        patches.append(patch); labels.append(str(int(label)))
    gaps=[rng.randint(5,9) for _ in range(len(patches)-1)]
    tw=sum(p.shape[1] for p in patches)+sum(gaps)
    canvas=np.zeros((HEIGHT,WIDTH),np.uint8)
    x=(WIDTH-tw)//2
    for i,patch in enumerate(patches):
        y=(HEIGHT-patch.shape[0])//2+rng.randint(-6,6)
        canvas[y:y+patch.shape[0],x:x+patch.shape[1]]=patch
        x+=patch.shape[1]+(gaps[i] if i<len(gaps) else 0)
    return canvas,"".join(labels)

def benchmark(output=ARTIFACTS):
    torch.set_num_threads(2)
    output=Path(output)
    weights=output/"digit-cnn.pt"
    digit_report=json.loads((output/"digit-report.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==digit_report["weights_sha256"]
    model=load_model(weights)
    prepare()
    dataset=load_split(train=False)
    rng=random.Random(SEED)
    sampled=rng.sample(range(len(dataset)),sum(length*50 for length in (2,3,4,5)))
    offset=0; totals=[];timings=[];wrong=[]
    for length in (2,3,4,5):
        exact=0; errors=0; count_ok=0; characters=0
        for k in range(50):
            ids=sampled[offset:offset+length];offset+=length
            canvas,target=make_sequence(dataset,ids,rng)
            start=time.perf_counter()
            try:result=recognize_number(model,canvas);guess=result["number"]
            except ValueError:guess=""
            timings.append((time.perf_counter()-start)*1000)
            exact+=int(guess==target);count_ok+=int(len(guess)==length)
            errors+=edit_distance(target,guess);characters+=len(target)
            if guess!=target and len(wrong)<10:
                wrong.append({"expected":target,"predicted":guess})
        totals.append({"length":length,"sequences":50,"exact_correct":exact,"segmentation_count_correct":count_ok,
                       "character_errors":errors,"characters":characters,
                       "exact_accuracy":exact/50,"character_error_rate":errors/characters})
    total=sum(x["sequences"] for x in totals);chars=sum(x["characters"] for x in totals)
    report={"dataset":"Synthetic sequences from distinct held-out MNIST test images",
            "scope":"One line of clearly separated, composited digits; not arbitrary handwriting photos or touching digits.",
            "seed":SEED,"sequences":total,"characters":chars,
            "exact_accuracy":sum(x["exact_correct"] for x in totals)/total,
            "segmentation_count_accuracy":sum(x["segmentation_count_correct"] for x in totals)/total,
            "character_error_rate":sum(x["character_errors"] for x in totals)/chars,
            "per_length":totals,"example_errors":wrong,
            "p50_ms":float(np.percentile(timings,50)),"p95_ms":float(np.percentile(timings,95)),
            "latency_scope":"segmentation, preprocessing and batch inference on local CPU; excludes HTTP",
            "weights_sha256":digit_report["weights_sha256"]}
    temp=output/"sequence-report.tmp";temp.write_text(json.dumps(report,indent=2),encoding="utf-8");temp.replace(output/"sequence-report.json")
    print(json.dumps(report,indent=2),flush=True)
    return report

if __name__=="__main__": benchmark()
