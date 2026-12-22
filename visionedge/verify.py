"""Run a trained-checkpoint and local-API smoke test using fixed fixtures."""
import hashlib
import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import numpy as np
import torch
from PIL import Image
from .data import load_split
from .model import load_model
from .server import ARTIFACTS, WEB, handler_for


def verify():
    weights=ARTIFACTS/'digit-cnn.pt';report=json.loads((ARTIFACTS/'digit-report.json').read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=report['weights_sha256']:
        raise RuntimeError('Checkpoint hash does not match the recorded report')
    torch.set_num_threads(2)
    model=load_model(weights)
    dataset=load_split(train=False)
    sample_indices=[next(i for i, label in enumerate(dataset.tensors[1]) if int(label)==digit) for digit in range(10)]
    results=[]
    with ThreadingHTTPServer(('127.0.0.1',0),handler_for(model,report,WEB)) as server:
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            for route in ['/', '/app.js', '/style.css','/api/status']:
                with urlopen(base+route,timeout=5) as response:
                    assert response.status==200 and response.read(),route
            for index in sample_indices:
                image,label=dataset[index]
                raw=(image.squeeze().numpy()*255).astype(np.uint8)
                pixels=np.asarray(Image.fromarray(raw).resize((56,56),Image.Resampling.LANCZOS)).flatten().tolist()
                payload=json.dumps({'pixels':pixels}).encode()
                with urlopen(Request(base+'/api/predict',data=payload,headers={'Content-Type':'application/json'}),timeout=5) as response:
                    result=json.load(response)
                assert abs(sum(result['scores'])-1)<1e-5
                results.append({'digit':int(label),'prediction':result['digit']})
            try:
                urlopen(Request(base+'/api/predict',data=json.dumps({'pixels':[0]*3136}).encode(),headers={'Content-Type':'application/json'}),timeout=5)
            except HTTPError as e:
                assert e.code==400;e.close()
            else:raise RuntimeError('Blank drawing was not rejected')
        finally:
            server.shutdown();thread.join()
    return {'status':'passed','sample_predictions':results,'correct':sum(r['digit']==r['prediction'] for r in results),'count':len(results),'held_out_accuracy':report['test']['accuracy'],'scope':'Ten fixed MNIST test examples through drawing preprocessing and HTTP, not a new generalization benchmark.'}

if __name__=='__main__': print(json.dumps(verify(),indent=2))
