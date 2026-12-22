"""Class-specific Grad-CAM on the trained digit CNN (no parameter updates)."""
import torch
import torch.nn.functional as F
from time import perf_counter

def explain_digit(model,x):
    if tuple(x.shape)!=(1,1,28,28):
        raise ValueError("Expected one normalized digit image.")
    start=perf_counter()
    with torch.enable_grad():
        x=x.detach().clone().requires_grad_(True)
        activation=model.features[:5](x)
        logits=model.classifier(model.features[5:](activation))
        target=int(logits.argmax(1).item())
        gradient=torch.autograd.grad(logits[0,target],activation,retain_graph=False,create_graph=False)[0]
        weights=gradient.mean(dim=(2,3),keepdim=True)
        heat=(weights*activation).sum(dim=1,keepdim=True).relu()
        heat=F.interpolate(heat,size=(28,28),mode="bilinear",align_corners=False)[0,0].detach()
        maximum=float(heat.max())
        heat=heat/maximum if maximum>1e-12 else torch.zeros_like(heat)
        return {"digit":target,"heatmap":heat.flatten().tolist(),"normalized_input":x.detach().flatten().tolist(),"width":28,"height":28,"processing_ms":(perf_counter()-start)*1000}
