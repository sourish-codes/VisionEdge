"""Reproducible fixed-batch CPU benchmark: PyTorch, ONNX FP32 and calibrated INT8."""
from pathlib import Path
import hashlib,json,statistics
from time import perf_counter
import numpy as np
import torch
from .data import load_split,BASE
from .model import load_model
ARTIFACTS=BASE/"artifacts"
WEIGHTS=ARTIFACTS/"digit-cnn.pt"
FP32=ARTIFACTS/"digit-cnn-fp32.onnx"
INT8=ARTIFACTS/"digit-cnn-int8.onnx"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    import onnx,onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader,QuantFormat,QuantType,quantize_static
    torch.set_num_threads(2)
    model=load_model(WEIGHTS)
    train=load_split(train=True);test=load_split(train=False)
    # Calibration draws only from training partition, never from held-out test.
    indices=np.random.default_rng(2026).choice(len(train),256,replace=False)
    x,y=test.tensors
    example=torch.zeros((1,1,28,28))
    torch.onnx.export(model,(example,),str(FP32),input_names=["pixels"],output_names=["logits"],opset_version=18,dynamo=True,external_data=False)
    onnx.checker.check_model(str(FP32))
    class Reader(CalibrationDataReader):
        def __init__(self):self.i=0
        def get_next(self):
            if self.i>=len(indices):return None
            sample=train.tensors[0][indices[self.i]:indices[self.i]+1].numpy();self.i+=1
            return {"pixels":sample}
        def rewind(self):self.i=0
    quantize_static(str(FP32),str(INT8),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["Conv","Gemm","MatMul"])
    onnx.checker.check_model(str(INT8))
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1;options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sessions=[ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"]) for path in (FP32,INT8)]
    def pytorch(inp):return model(torch.from_numpy(inp)).detach().numpy()
    def make_run(session):return lambda inp:session.run(["logits"],{"pixels":inp})[0]
    runners=[("PyTorch FP32",WEIGHTS,pytorch),("ONNX FP32",FP32,make_run(sessions[0])),("ONNX INT8 QDQ",INT8,make_run(sessions[1]))]
    report={"scope":"All 10,000 official MNIST test examples; 256 training-only calibration samples; fixed batch 1, 2 CPU threads. Warm timing excludes preprocessing, model loading and HTTP but includes framework invocation.","device":"CPU","torch":torch.__version__,"onnxruntime":ort.__version__,"weights_sha256":sha(WEIGHTS),"calibration_seed":2026,"test_examples":len(test),"calibration_examples":256,"results":[]}
    reference=None
    with torch.inference_mode():
        for name,path,fn in runners:
            for i in range(30):fn(x[i:i+1].numpy())
            predictions=[];times=[]
            for i in range(len(test)):
                inp=x[i:i+1].numpy()
                start=perf_counter();out=fn(inp);elapsed=(perf_counter()-start)*1000
                predictions.append(int(np.argmax(out[0])))
                if i<1000:times.append(elapsed)
            accuracy=float(np.mean(np.asarray(predictions)==y.numpy()))
            if reference is None:reference=np.asarray(predictions)
            agreement=float(np.mean(np.asarray(predictions)==reference))
            result={"mode":name,"size_bytes":path.stat().st_size,"accuracy":accuracy,"agreement_with_pytorch":agreement,"p50_ms":statistics.median(times),"p95_ms":float(np.percentile(times,95)),"timed_examples":len(times),"sha256":sha(path)}
            report["results"].append(result);print(result,flush=True)
    (ARTIFACTS/"optimization-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":run()
