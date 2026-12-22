"""Train with a fixed validation cut; score the untouched test set once."""
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from .data import BASE, DEFAULT_DATA, load_split, prepare
from .model import DigitCNN,load_model

ARTIFACTS=BASE/"artifacts"
SEED=42

def classification_metrics(matrix):
    matrix=np.asarray(matrix,dtype=np.int64)
    tp=np.diag(matrix)
    support=matrix.sum(axis=1)
    predicted=matrix.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.zeros(10),where=predicted!=0)
    recall=np.divide(tp,support,out=np.zeros(10),where=support!=0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(10),where=(precision+recall)!=0)
    return {"accuracy":float(tp.sum()/matrix.sum()) if matrix.sum() else 0.0,
            "macro_f1":float(f1.mean()), "per_class_recall":recall.tolist(),
            "confusion_matrix":matrix.tolist()}

@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval()
    matrix=torch.zeros((10,10),dtype=torch.int64)
    for x,y in loader:
        preds=model(x.to(device)).argmax(1).cpu()
        matrix+=torch.bincount(10*y+preds,minlength=100).reshape(10,10)
    return classification_metrics(matrix.numpy())

def train(epochs=3, batch=128, device="cpu", data=DEFAULT_DATA, output=ARTIFACTS):
    if not 1<=epochs<=30 or not 16<=batch<=512:
        raise ValueError("Use 1–30 epochs and batch size 16–512")
    if device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable on this computer")
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    prepare(data)
    full=load_split(data,True)
    training,validation=random_split(full,[55000,5000],generator=torch.Generator().manual_seed(SEED))
    train_loader=DataLoader(training,batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(SEED+1))
    val_loader=DataLoader(validation,batch_size=256)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model=DigitCNN().to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.0001)
    criterion=nn.CrossEntropyLoss()
    best=-1.0;history=[];started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();total=0.0;seen=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device)
            optim.zero_grad(set_to_none=True)
            logits=model(x);loss=criterion(logits,y);loss.backward();optim.step()
            total+=float(loss.detach())*len(x);seen+=len(x)
        measured=evaluate(model,val_loader,device)
        row={"epoch":epoch,"training_loss":total/seen,"validation_accuracy":measured["accuracy"]}
        history.append(row);print(json.dumps(row),flush=True)
        if measured["accuracy"]>best:
            best=measured["accuracy"];best_epoch=epoch
            tmp=output/"digit-cnn.tmp";torch.save(model.state_dict(),tmp);tmp.replace(output/"digit-cnn.pt")
    duration=time.perf_counter()-started
    check=load_model(output/"digit-cnn.pt",device)
    test_data=load_split(data,False)
    test=evaluate(check,DataLoader(test_data,batch_size=256),device)
    def sync():
        if device=="cuda":torch.cuda.synchronize()
    timings=[]
    with torch.inference_mode():
        for i in range(20):check(test_data[i][0].unsqueeze(0).to(device))
        sync()
        for i in range(200):
            x=test_data[i][0].unsqueeze(0).to(device)
            sync();s=time.perf_counter();check(x);sync()
            timings.append((time.perf_counter()-s)*1000)
    weights=output/"digit-cnn.pt"
    report={"dataset":"MNIST","dataset_counts":{"train":55000,"validation":5000,"test":10000},
      "seed":SEED,"epochs":epochs,"best_epoch":best_epoch,"batch_size":batch,
      "device":device,"torch_version":torch.__version__,"platform":platform.system(),
      "threads":torch.get_num_threads(),"history":history,"test":test,"training_seconds":duration,
      "parameters":sum(p.numel() for p in check.parameters()),"weights_bytes":weights.stat().st_size,
      "weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest(),
      "inference":{"samples":200,"p50_ms":float(np.percentile(timings,50)),"p95_ms":float(np.percentile(timings,95)),
                   "scope":"warm batch-1 model forward only; excludes preprocessing and HTTP"}}
    temp=output/"digit-report.tmp";temp.write_text(json.dumps(report,indent=2),encoding="utf-8");temp.replace(output/"digit-report.json")
    print(json.dumps({"test_accuracy":test["accuracy"],"macro_f1":test["macro_f1"],"inference":report["inference"],"training_seconds":duration},indent=2),flush=True)
    return report
