"""Separated handwritten number recognition with traceable segmentation."""
from dataclasses import dataclass
import numpy as np
import torch
from PIL import Image
from .preprocess import normalize, INPUT_SIZE

WIDTH, HEIGHT = 224, 72
MAX_DIGITS = 8

@dataclass(frozen=True)
class Segment:
    left: int
    top: int
    right: int
    bottom: int

    def box(self):
        return [self.left,self.top,self.right,self.bottom]

def _runs(occupied):
    padded=np.pad(occupied.astype(np.int8),1)
    edges=np.diff(padded)
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

def segment_number(pixels):
    """Split one horizontal line of non-touching digits using ink projections."""
    arr=np.asarray(pixels)
    if arr.shape!=(HEIGHT,WIDTH) or not np.issubdtype(arr.dtype,np.number) or not np.isfinite(arr).all() or arr.min()<0 or arr.max()>255:
        raise ValueError("Expected a 224 x 72 grayscale number")
    arr=arr.astype(np.uint8)
    peak=int(arr.max())
    if peak<40:
        raise ValueError("No clear handwriting found")
    threshold=max(35,int(peak*.22))
    ink=arr>=threshold
    # Remove isolated dots without suppressing continuous thin pen strokes.
    padded=np.pad(ink.astype(np.uint8),1)
    neighbors=sum(padded[dy:dy+HEIGHT,dx:dx+WIDTH] for dy in range(3) for dx in range(3))
    ink &= neighbors>=3
    runs=_runs(ink.sum(axis=0)>0)
    merged=[]
    for left,right in runs:
        if merged and left-merged[-1][1]<=1:
            merged[-1]=(merged[-1][0],right)
        else:merged.append((left,right))
    segments=[]
    for left,right in merged:
        local=ink[:,left:right]
        yy,xx=np.nonzero(local)
        if len(yy)<8 or yy.max()-yy.min()+1<5:
            continue
        top,bottom=int(yy.min()),int(yy.max()+1)
        segments.append(Segment(int(left+xx.min()),top,int(left+xx.max()+1),bottom))
    if not segments:
        raise ValueError("Draw or upload at least one clear digit")
    if len(segments)>MAX_DIGITS:
        raise ValueError("Use at most eight separated digits")
    return segments

def segment_tensor(pixels,segment):
    arr=np.asarray(pixels,dtype=np.uint8)
    crop=arr[segment.top:segment.bottom,segment.left:segment.right]
    h,w=crop.shape
    scale=47/max(h,w)
    resized=Image.fromarray(crop).resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS)
    sample=np.zeros((INPUT_SIZE,INPUT_SIZE),dtype=np.uint8)
    patch=np.asarray(resized)
    y=(INPUT_SIZE-patch.shape[0])//2;x=(INPUT_SIZE-patch.shape[1])//2
    sample[y:y+patch.shape[0],x:x+patch.shape[1]]=patch
    return normalize(sample)

@torch.inference_mode()
def recognize_number(model,pixels):
    segments=segment_number(pixels)
    batch=torch.cat([segment_tensor(pixels,seg) for seg in segments],dim=0)
    scores=torch.softmax(model(batch),dim=1).cpu().numpy()
    if scores.shape!=(len(segments),10) or not np.isfinite(scores).all():
        raise ValueError("Invalid classifier output")
    digits=[]
    for seg,score in zip(segments,scores):
        d=int(np.argmax(score))
        digits.append({"digit":d,"score":float(score[d]),"scores":score.tolist(),"box":seg.box()})
    warnings=[]
    if any((s.right-s.left)>1.28*(s.bottom-s.top) for s in segments):
        warnings.append("A very wide region may contain touching digits. Leave a small gap between digits.")
    if any(d["score"]<.75 for d in digits):
        warnings.append("One or more digits have a low model score. Try clearer handwriting.")
    return {"number":"".join(str(d["digit"]) for d in digits),"digits":digits,
            "count":len(digits),"warnings":warnings}
