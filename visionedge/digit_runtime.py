"""Verified ONNX digit runtimes, initialized lazily from the benchmark artifacts."""
import hashlib,json
from pathlib import Path
import importlib.util
import numpy as np
from .data import BASE
ARTIFACTS=BASE/"artifacts"
ENGINES={"onnx-fp32":("digit-cnn-fp32.onnx","ONNX FP32"),"onnx-int8":("digit-cnn-int8.onnx","ONNX INT8 QDQ")}
def checked_runtimes(weights_hash):
    path=ARTIFACTS/"optimization-report.json"
    if not path.is_file() or path.stat().st_size>1024*1024 or importlib.util.find_spec("onnxruntime") is None:return {},None
    report=json.loads(path.read_text(encoding="utf-8"))
    if report.get("weights_sha256")!=weights_hash:return {},None
    modes={}
    for key,(file,label) in ENGINES.items():
        p=ARTIFACTS/file
        result=next((r for r in report.get("results",[]) if r.get("mode")==label),None)
        if result and p.is_file() and p.stat().st_size<16*1024*1024 and hashlib.sha256(p.read_bytes()).hexdigest()==result.get("sha256"):
            modes[key]=p
    return modes,report if len(modes)==len(ENGINES) else None
class DigitRuntimes:
    def __init__(self,paths):
        self.paths=paths;self.sessions={}
    def predict(self,engine,x):
        if engine not in self.paths:raise ValueError("Runtime unavailable")
        if engine not in self.sessions:
            import onnxruntime as ort
            options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
            self.sessions[engine]=ort.InferenceSession(str(self.paths[engine]),sess_options=options,providers=["CPUExecutionProvider"])
        return self.sessions[engine].run(["logits"],{"pixels":np.ascontiguousarray(x,dtype=np.float32)})[0]
