"""General object and scene image similarity; no biometric matching or identity system."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
ARTIFACTS=Path(__file__).resolve().parents[1]/"artifacts"
PATH=ARTIFACTS/"dinov2-small"
MODEL_ID="facebook/dinov2-small"
REVISION="ed25f3a31f01632728cabb09d1542f84ab7b0056"
FILES=("config.json","preprocessor_config.json","model.safetensors")
def prepared():
    return all((PATH/f).is_file() for f in FILES)
def prepare():
    if prepared():return
    import truststore
    truststore.inject_into_ssl()
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_ID,revision=REVISION,local_dir=PATH,allow_patterns=list(FILES),token=False,max_workers=2)
    if not prepared():raise ValueError("Incomplete DINOv2 checkpoint")
    print("Pinned DINOv2 safetensors prepared.",flush=True)
def unit_vector(values):
    x=np.asarray(values,dtype=np.float32)
    if x.shape!=(384,) or not np.isfinite(x).all():raise ValueError("Expected a finite 384-dimensional vector")
    norm=float(np.linalg.norm(x))
    if norm<=1e-9:raise ValueError("Empty embedding")
    return x/norm
def cosine(a,b):
    return float(np.clip(np.dot(unit_vector(a),unit_vector(b)),-1,1))
class VisualSearch:
    def __init__(self):
        if not prepared():raise ValueError("Prepare DINOv2 checkpoint first.")
        from transformers import AutoImageProcessor,AutoModel
        self.processor=AutoImageProcessor.from_pretrained(str(PATH),local_files_only=True)
        self.model=AutoModel.from_pretrained(str(PATH),local_files_only=True,use_safetensors=True)
        self.model.eval()
    @torch.inference_mode()
    def embed(self,image):
        start=perf_counter()
        inputs=self.processor(images=image.convert("RGB"),return_tensors="pt")
        hidden=self.model(**inputs).last_hidden_state[0,0].cpu().numpy()
        return {"embedding":unit_vector(hidden).tolist(),"dimensions":384,"processing_ms":(perf_counter()-start)*1000,"model":MODEL_ID}
class LazyVisualSearch:
    def __init__(self):self.inner=None
    def embed(self,image):
        if self.inner is None:self.inner=VisualSearch()
        return self.inner.embed(image)
if __name__=="__main__":prepare()
