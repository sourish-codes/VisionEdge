"""Offline semantic segmentation and optional small VLM scene descriptions."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,base64,io
from time import perf_counter
from PIL import Image
import numpy as np

ARTIFACTS=Path(__file__).resolve().parents[1]/"artifacts"
SEG_PATH=ARTIFACTS/"deeplab_v3.tflite"
SEG_SIZE=2780176
SEG_SHA="ff36e24d40547fe9e645e2f4e8745d1876d6e38b332d39a82f0bf0f5d1d561b3"
SEG_URL="https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-DeepLab-V3/resolve/main/deeplab_v3.tflite"
LABELS=("background","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair","cow","dining table","dog","horse","motorbike","person","potted plant","sheep","sofa","train","tv")
PALETTE=("#242a25","#f3bd75","#819ccb","#f2a6a3","#94b99b","#c5adce","#d99863","#aab8e0","#e0a76a","#9ba8af","#c1c88a","#a87b91","#77b2b0","#d4aa9c","#d4c97d","#e5aaad","#87b16f","#c1a9d5","#8d9f92","#758eb5","#e0c2a5")
VLM_ID="HuggingFaceTB/SmolVLM-256M-Instruct"
VLM_REV="d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
VLM_DIR=ARTIFACTS/"smolvlm-256m"
VLM_FILES=("added_tokens.json","chat_template.json","config.json","generation_config.json","merges.txt","model.safetensors","preprocessor_config.json","processor_config.json","special_tokens_map.json","tokenizer.json","tokenizer_config.json","vocab.json")
def segment_ready():
    return SEG_PATH.is_file() and SEG_PATH.stat().st_size==SEG_SIZE and hashlib.sha256(SEG_PATH.read_bytes()).hexdigest()==SEG_SHA
def caption_ready():
    return all((VLM_DIR/name).is_file() for name in VLM_FILES)
def prepare_seg():
    import truststore
    truststore.inject_into_ssl()
    if segment_ready():return
    with urlopen(Request(SEG_URL,headers={"User-Agent":"VisionEdge/0.7"}),timeout=30) as r:blob=r.read(SEG_SIZE+1)
    if len(blob)!=SEG_SIZE or hashlib.sha256(blob).hexdigest()!=SEG_SHA:raise ValueError("Unexpected semantic segmenter checksum")
    SEG_PATH.parent.mkdir(exist_ok=True);tmp=SEG_PATH.with_suffix(".tmp");tmp.write_bytes(blob);tmp.replace(SEG_PATH)
    print("DeepLab model checksum verified.",flush=True)
def prepare_caption():
    import truststore
    truststore.inject_into_ssl()
    from huggingface_hub import snapshot_download
    print("Downloading pinned SmolVLM checkpoint (about 513 MB, safetensors only)...",flush=True)
    snapshot_download(repo_id=VLM_ID,revision=VLM_REV,local_dir=VLM_DIR,allow_patterns=list(VLM_FILES),max_workers=2,token=False)
    if not caption_ready():raise RuntimeError("Incomplete caption checkpoint")
    print("SmolVLM checkpoint prepared.",flush=True)
def regions(mask):
    counts=np.bincount(np.asarray(mask,dtype=np.uint8).ravel(),minlength=len(LABELS))
    size=max(1,int(counts.sum()))
    return sorted([{"id":i,"label":label,"color":PALETTE[i],"pixels":int(counts[i]),"coverage":float(counts[i]/size)} for i,label in enumerate(LABELS) if counts[i]>0],key=lambda x:-x["pixels"])
class SceneSegmenter:
    def __init__(self):
        if not segment_ready():raise ValueError("Prepare verified segmentation model first.")
        import mediapipe as mp
        self.mp=mp;v=mp.tasks.vision
        self.runner=v.ImageSegmenter.create_from_options(v.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(SEG_PATH)),running_mode=v.RunningMode.IMAGE,output_category_mask=True,output_confidence_masks=False))
    def segment(self,image):
        start=perf_counter()
        sample=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(image.convert("RGB"),dtype=np.uint8))
        result=self.runner.segment(sample)
        mask=np.squeeze(result.category_mask.numpy_view()).astype(np.uint8)
        if mask.ndim!=2 or mask.size==0 or np.max(mask)>=len(LABELS):raise ValueError("Unexpected segmentation result")
        rows=regions(mask)
        palette=np.array([list(bytes.fromhex(c[1:])) for c in PALETTE],dtype=np.uint8)
        color=Image.fromarray(palette[mask]);color.thumbnail((512,512),Image.Resampling.NEAREST)
        buf=io.BytesIO();color.save(buf,format="PNG")
        return {"regions":rows,"color_mask":base64.b64encode(buf.getvalue()).decode("ascii"),"mask_width":color.width,"mask_height":color.height,"processing_ms":(perf_counter()-start)*1000,"model":"DeepLab v3 · Pascal VOC"}
    def close(self):self.runner.close()
class LazySceneSegmenter:
    def __init__(self):self.inner=None
    def segment(self,image):
        if self.inner is None:self.inner=SceneSegmenter()
        return self.inner.segment(image)
class SceneCaptioner:
    def __init__(self):
        if not caption_ready():raise ValueError("Prepare the local caption model first.")
        import torch
        from transformers import AutoProcessor,AutoModelForMultimodalLM
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(str(VLM_DIR),local_files_only=True)
        self.model=AutoModelForMultimodalLM.from_pretrained(str(VLM_DIR),local_files_only=True,use_safetensors=True,dtype=torch.float32)
        self.model.eval()
    def describe(self,image):
        with self.torch.inference_mode():
            start=perf_counter()
            image=image.convert("RGB");image.thumbnail((512,512))
            message=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":"Describe the visible objects and scene in one short sentence. Do not identify people, infer sensitive attributes or feelings, or invent details."}]}]
            inputs=self.processor.apply_chat_template(message,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")
            ids=self.model.generate(**inputs,max_new_tokens=48,do_sample=False)
            text=self.processor.decode(ids[0][inputs["input_ids"].shape[-1]:],skip_special_tokens=True).strip()
            return {"caption":text,"processing_ms":(perf_counter()-start)*1000,"model":VLM_ID,"warning":"Generated descriptions can be inaccurate; verify against the image."}
class LazySceneCaptioner:
    def __init__(self):self.inner=None
    def describe(self,image):
        if self.inner is None:self.inner=SceneCaptioner()
        return self.inner.describe(image)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--caption",action="store_true");args=p.parse_args()
    prepare_seg()
    if args.caption:prepare_caption()
