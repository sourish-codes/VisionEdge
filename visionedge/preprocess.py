"""Normalize light ink on a dark background to the model's training format."""
import numpy as np
from PIL import Image
import torch

INPUT_SIZE=56

def normalize(pixels):
    arr = np.asarray(pixels)
    if arr.shape != (INPUT_SIZE, INPUT_SIZE) or not np.issubdtype(arr.dtype,np.number):
        raise ValueError("Expected a 56 x 56 grayscale image")
    if not np.isfinite(arr).all() or arr.min()<0 or arr.max()>255:
        raise ValueError("Pixel values must be finite and between 0 and 255")
    arr = arr.astype(np.uint8)
    ink = arr >= 48
    yy,xx = np.nonzero(ink)
    if len(yy)<6:
        raise ValueError("Draw a digit first")
    crop = arr[yy.min():yy.max()+1,xx.min():xx.max()+1]
    h,w=crop.shape
    scale=20/max(h,w)
    scaled=Image.fromarray(crop).resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS)
    image=np.zeros((28,28),dtype=np.uint8)
    digit=np.asarray(scaled)
    y=(28-digit.shape[0])//2; x=(28-digit.shape[1])//2
    image[y:y+digit.shape[0],x:x+digit.shape[1]]=digit
    # Translate by center of mass without wrapping ink across image edges.
    mass=float(image.sum())
    if mass:
        cy,cx=np.indices(image.shape)
        dy=int(round(13.5-float((cy*image).sum())/mass))
        dx=int(round(13.5-float((cx*image).sum())/mass))
        shifted=np.zeros_like(image)
        ys=max(0,-dy); ye=min(28,28-dy); xs=max(0,-dx); xe=min(28,28-dx)
        if ye>ys and xe>xs:
            shifted[ys+dy:ye+dy,xs+dx:xe+dx]=image[ys:ye,xs:xe]
            image=shifted
    return torch.from_numpy(image.copy()).float().div_(255).reshape(1,1,28,28)
