"""Local-only digit inference workbench. No image retention or network upload."""
import hashlib
import base64
import binascii
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import torch
from .data import BASE
from .model import load_model
from .preprocess import normalize, INPUT_SIZE
from .sequence import recognize_number, WIDTH, HEIGHT
from .detector import ObjectDetector, decode_image, WEIGHTS as DETECTOR_WEIGHTS
from .ocr import LazyHandwritingOCR, prepared as ocr_prepared
from .motion import LazyMotionLab, prepared as motion_prepared
from .expression import LazyExpressionLab, prepared as expression_prepared
from .scene import LazySceneSegmenter, LazySceneCaptioner, segment_ready, caption_ready
from .quality_segmenter import LazyQualitySegmenter, valid as quality_ready
from .digit_runtime import checked_runtimes, DigitRuntimes
from .explain import explain_digit
from .visual_search import LazyVisualSearch, prepared as visual_search_prepared
from .video_action import LazyVideoAction, prepared as action_prepared, validate_clip

ARTIFACTS = BASE / "artifacts"
WEB = BASE / "web"
MAX_BODY=80000

def handler_for(model, report, web=WEB, sequence_report=None, detector=None, detector_report=None, ocr=None, ocr_report=None, motion=None, motion_report=None, expression=None, expression_report=None, segmenter=None, captioner=None, scene_report=None, quality_segmenter=None, digit_runtimes=None, optimization_report=None, visual_search=None, visual_search_report=None, action=None, action_report=None):
    lock=Lock();caption_lock=Lock()
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(8)
        def send(self,status,body,content_type):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers();self.wfile.write(body)
        def json(self,status,data):
            self.send(status,json.dumps(data,allow_nan=False).encode(),"application/json; charset=utf-8")
        def checked(self):
            host=self.headers.get_all("Host",[])
            permitted={f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"}
            origin=self.headers.get_all("Origin",[])
            if len(host)!=1 or host[0].lower() not in permitted or len(origin)>1 or (origin and origin[0].lower()!="http://"+host[0].lower()):
                self.close_connection=True;self.json(403,{"error":"Use the local VisionEdge address."});return None
            if self.headers.get("Sec-Fetch-Site")=="cross-site":
                self.close_connection=True;self.json(403,{"error":"Cross-site calls are not allowed."});return None
            path=urlsplit(self.path)
            if path.scheme or path.netloc or not path.path.startswith("/"):
                self.json(400,{"error":"Invalid request target."});return None
            return path.path
        def do_GET(self):
            path=self.checked()
            if path is None:return
            if path=="/api/status":
                return self.json(200,{"ready":model is not None,"report":report,"sequence_report":sequence_report,"detector_ready":detector is not None,"detector_report":detector_report,"ocr_ready":ocr is not None,"ocr_report":ocr_report,"motion_ready":motion is not None,"motion_report":motion_report,"expression_ready":expression is not None,"expression_report":expression_report,"segment_ready":segmenter is not None,"caption_ready":captioner is not None,"scene_report":scene_report,"quality_ready":quality_segmenter is not None,"digit_engines":["pytorch"]+(list(digit_runtimes.paths) if digit_runtimes is not None else []),"optimization_report":optimization_report,"visual_search_ready":visual_search is not None,"visual_search_report":visual_search_report,"action_ready":action is not None,"action_report":action_report})
            allowed={"/":("home.html","text/html"),"/guide":("guide.html","text/html"),"/home.js":("home.js","text/javascript"),"/evaluation":("evaluation.html","text/html"),"/evaluation.js":("evaluation.js","text/javascript"),"/visual-search":("visual-search.html","text/html"),"/visual-search.js":("visual-search.js","text/javascript"),"/action":("action.html","text/html"),"/action.js":("action.js","text/javascript"),"/text":("text.html","text/html"),"/text.js":("text.js","text/javascript"),"/motion":("motion.html","text/html"),"/motion.js":("motion.js","text/javascript"),"/expression":("expression.html","text/html"),"/expression.js":("expression.js","text/javascript"),"/scene":("scene.html","text/html"),"/scene.js":("scene.js","text/javascript"),"/digit":("index.html","text/html"),"/objects":("objects.html","text/html"),"/objects.js":("objects.js","text/javascript"),"/tracker.js":("tracker.js","text/javascript"),"/number":("number.html","text/html"),"/number.js":("number.js","text/javascript"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
            if path not in allowed:return self.json(404,{"error":"Not found"})
            file,mime=allowed[path]
            try:self.send(200,(web/file).read_bytes(),mime+"; charset=utf-8")
            except OSError:self.json(503,{"error":"UI file not available"})
        def do_POST(self):
            path=self.checked()
            if path is None:return
            if path=="/api/embed":
                if visual_search is None:return self.json(503,{"error":"Prepare the local visual embedding model first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=1100000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    if not isinstance(raw,dict) or type(raw.get("image"))!=str:raise ValueError
                    frame=decode_image(base64.b64decode(raw["image"],validate=True))
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use a valid bounded object or scene image."})
                try:
                    with lock:result=visual_search.embed(frame)
                    return self.json(200,result)
                except (ValueError,RuntimeError,ImportError,OSError):return self.json(500,{"error":"Local visual embedding failed."})
            if path=="/api/action":
                if action is None:return self.json(503,{"error":"Prepare the verified action model first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=2500000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    frames=raw["frames"]
                    if type(frames)!=list or len(frames)!=16 or any(type(f)!=str or len(f)>150000 for f in frames):raise ValueError
                    images=[decode_image(base64.b64decode(f,validate=True)) for f in frames]
                    validate_clip(images)
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use exactly 16 bounded, equal-sized video frames."})
                try:
                    with lock:result=action.predict(images)
                    return self.json(200,result)
                except (ValueError,RuntimeError,ImportError,OSError):return self.json(500,{"error":"Local video-action inference failed."})
            if path in {"/api/segment","/api/caption"}:
                runner=segmenter if path=="/api/segment" else captioner
                if runner is None:return self.json(503,{"error":"Prepare the requested local scene model first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=1100000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    if not isinstance(raw,dict) or type(raw.get("image"))!=str:raise ValueError
                    mode=raw.get("mode","fast")
                    if path=="/api/segment" and mode not in ("fast","quality"):raise ValueError
                    if path=="/api/segment" and mode=="quality":
                        if quality_segmenter is None:return self.json(503,{"error":"Quality segmenter unavailable."})
                        runner=quality_segmenter
                    frame=decode_image(base64.b64decode(raw["image"],validate=True))
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use a valid bounded scene image."})
                try:
                    with (lock if path=="/api/segment" else caption_lock):result=runner.segment(frame) if path=="/api/segment" else runner.describe(frame)
                    return self.json(200,result)
                except (ValueError,RuntimeError,ImportError,OSError):
                    return self.json(500,{"error":"Local scene inference failed."})
            if path=="/api/expression":
                if expression is None:return self.json(503,{"error":"Prepare the visible expression model first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=1100000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    if not isinstance(raw,dict) or type(raw.get("image"))!=str:raise ValueError
                    if raw.get("consent") is not True:return self.json(403,{"error":"Confirm consent before analyzing facial cues."})
                    frame=decode_image(base64.b64decode(raw["image"],validate=True))
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use a valid bounded consented frame."})
                try:
                    with lock:result=expression.analyze(frame)
                    return self.json(200,result)
                except (ValueError,RuntimeError,ImportError,OSError):
                    return self.json(500,{"error":"Local expression inference failed."})
            if path=="/api/motion":
                if motion is None:return self.json(503,{"error":"Prepare pose and gesture models first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=1100000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    if not isinstance(raw,dict) or type(raw.get("image"))!=str:raise ValueError
                    mode=raw.get("mode","both");mask=raw.get("mask",False)
                    if mode not in ("pose","gesture","both") or type(mask)!=bool:raise ValueError
                    frame=decode_image(base64.b64decode(raw["image"],validate=True))
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use a valid bounded frame and analysis mode."})
                try:
                    with lock:result=motion.analyze(frame,mode,mask)
                    return self.json(200,result)
                except (ValueError,RuntimeError,ImportError,OSError):
                    return self.json(500,{"error":"Local motion inference failed."})
            if path=="/api/ocr":
                if ocr is None:return self.json(503,{"error":"Prepare the local handwritten text model first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=1100000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    if not isinstance(raw,dict) or type(raw.get("image"))!=str:raise ValueError
                    frame=decode_image(base64.b64decode(raw["image"],validate=True))
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use a valid bounded single-line image."})
                try:
                    with lock:result=ocr.recognize(frame)
                    return self.json(200,result)
                except ValueError:return self.json(400,{"error":"Use a readable single text line with visible dark ink."})
                except (RuntimeError,ImportError,OSError):return self.json(500,{"error":"Local OCR inference failed."})
            if path=="/api/detect":
                if detector is None:return self.json(503,{"error":"Prepare the object detector first."})
                if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
                try:
                    lengths=self.headers.get_all("Content-Length",[])
                    if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError
                    n=int(lengths[0])
                    if not 1<=n<=1100000:raise ValueError
                    raw=json.loads(self.rfile.read(n))
                    if not isinstance(raw,dict) or type(raw.get("image"))!=str:raise ValueError
                    threshold=raw.get("threshold",.45)
                    if type(threshold) not in (int,float) or not .1<=threshold<=.95:raise ValueError
                    frame=decode_image(base64.b64decode(raw["image"],validate=True))
                except (ValueError,KeyError,TypeError,TimeoutError,RecursionError,OSError,binascii.Error):
                    self.close_connection=True;return self.json(400,{"error":"Use a valid bounded image and threshold."})
                try:
                    with lock:result=detector.detect(frame,threshold)
                    return self.json(200,result)
                except (ValueError,RuntimeError):
                    return self.json(500,{"error":"Local detector failed."})
            if path not in {"/api/predict","/api/number","/api/explain"}:return self.json(404,{"error":"Not found"})
            if model is None:return self.json(503,{"error":"Train the digit model first"})
            if self.headers.get_content_type()!="application/json":return self.json(415,{"error":"Expected JSON"})
            try:
                lengths=self.headers.get_all("Content-Length",[])
                if self.headers.get("Transfer-Encoding") or len(lengths)!=1:raise ValueError("Invalid length")
                n=int(lengths[0])
                if not 1<=n<=(MAX_BODY if path=="/api/number" else 20000):raise ValueError("Request too large or empty")
                raw=json.loads(self.rfile.read(n))
                pixels=raw["pixels"]
                engine=raw.get("engine","pytorch")
                if path=="/api/predict" and engine not in ["pytorch"]+([] if digit_runtimes is None else list(digit_runtimes.paths)):
                    raise ValueError("Runtime unavailable")
                shape=(HEIGHT,WIDTH) if path=="/api/number" else (INPUT_SIZE,INPUT_SIZE)
                if not isinstance(pixels,list) or len(pixels)!=shape[0]*shape[1] or any(type(v)!=int or not 0<=v<=255 for v in pixels):
                    raise ValueError("Expected integer grayscale pixels")
                image=np.asarray(pixels,dtype=np.uint8).reshape(shape)
                if path in ("/api/predict","/api/explain"):x=normalize(image)
            except (ValueError,KeyError,TypeError,TimeoutError,RecursionError):
                self.close_connection=True;return self.json(400,{"error":"Input must be a valid grayscale drawing with visible ink."})
            if path=="/api/explain":
                try:
                    with lock:result=explain_digit(model,x)
                    return self.json(200,result)
                except (ValueError,RuntimeError):return self.json(500,{"error":"Local explanation failed."})
            if path=="/api/number":
                try:
                    with lock:
                        start=perf_counter();result=recognize_number(model,image);result["inference_ms"]=(perf_counter()-start)*1000
                    return self.json(200,result)
                except ValueError as e:return self.json(400,{"error":str(e)})
                except RuntimeError:return self.json(500,{"error":"Local number inference failed"})
            try:
                with lock,torch.inference_mode():
                    start=perf_counter()
                    logits=model(x) if engine=="pytorch" else torch.from_numpy(digit_runtimes.predict(engine,x.numpy()))
                    elapsed=(perf_counter()-start)*1000
                    scores=torch.softmax(logits,dim=1)[0].tolist()
                if not all(math.isfinite(s) for s in scores):raise ValueError("Invalid inference scores")
                digit=max(range(10),key=lambda k:scores[k])
                return self.json(200,{"digit":digit,"scores":scores,"inference_ms":elapsed,"engine":engine})
            except (RuntimeError,ValueError):
                return self.json(500,{"error":"Local model inference failed"})
    return Handler

def serve(port=8001):
    if not 1024<=port<=65535:raise ValueError("Port must be 1024–65535")
    torch.set_num_threads(2)
    model=None;report=None;sequence_report=None;detector=None;detector_report=None
    weights=ARTIFACTS/"digit-cnn.pt";metrics=ARTIFACTS/"digit-report.json"
    if weights.is_file() and metrics.is_file():
        if weights.stat().st_size>16*1024*1024 or metrics.stat().st_size>1024*1024:
            raise ValueError("Unexpected artifact size")
        with metrics.open(encoding="utf-8") as f:report=json.load(f)
        if hashlib.sha256(weights.read_bytes()).hexdigest()!=report["weights_sha256"]:
            raise ValueError("Weights do not match training report; retrain the model.")
        model=load_model(weights)
        seq_path=ARTIFACTS/"sequence-report.json"
        if seq_path.is_file() and seq_path.stat().st_size<=1024*1024:
            candidate=json.loads(seq_path.read_text(encoding="utf-8"))
            if candidate.get("weights_sha256")==report["weights_sha256"]:sequence_report=candidate
    if DETECTOR_WEIGHTS.is_file():
        detector=ObjectDetector()
        detector_path=ARTIFACTS/"detector-report.json"
        if detector_path.is_file() and detector_path.stat().st_size<=1024*1024:
            candidate=json.loads(detector_path.read_text(encoding="utf-8"))
            if candidate.get("weights_sha256")==hashlib.sha256(DETECTOR_WEIGHTS.read_bytes()).hexdigest():detector_report=candidate
    ocr=LazyHandwritingOCR() if ocr_prepared() else None
    ocr_report=None
    ocr_path=ARTIFACTS/"ocr-smoke-report.json"
    if ocr is not None and ocr_path.is_file() and ocr_path.stat().st_size<=1024*1024:
        ocr_report=json.loads(ocr_path.read_text(encoding="utf-8"))
    motion=LazyMotionLab() if motion_prepared() else None
    motion_report=None
    motion_path=ARTIFACTS/"motion-report.json"
    if motion is not None and motion_path.is_file() and motion_path.stat().st_size<=1024*1024:
        motion_report=json.loads(motion_path.read_text(encoding="utf-8"))
    expression=LazyExpressionLab() if expression_prepared() else None
    expression_report=None
    expression_path=ARTIFACTS/"expression-report.json"
    if expression is not None and expression_path.is_file() and expression_path.stat().st_size<=1024*1024:
        expression_report=json.loads(expression_path.read_text(encoding="utf-8"))
    segmenter=LazySceneSegmenter() if segment_ready() else None
    quality_segmenter=LazyQualitySegmenter() if quality_ready() else None
    captioner=LazySceneCaptioner() if caption_ready() else None
    scene_report=None
    scene_path=ARTIFACTS/"scene-report.json"
    if segmenter is not None and scene_path.is_file() and scene_path.stat().st_size<=1024*1024:
        scene_report=json.loads(scene_path.read_text(encoding="utf-8"))
    runtime_paths,optimization_report=checked_runtimes(report["weights_sha256"]) if report else ({},None)
    digit_runtimes=DigitRuntimes(runtime_paths) if runtime_paths else None
    visual_search=LazyVisualSearch() if visual_search_prepared() else None
    action=LazyVideoAction() if action_prepared() else None
    visual_search_report=None;action_report=None
    for name,runner in (("visual-search",visual_search),("action",action)):
        path=ARTIFACTS/(name+"-report.json")
        if runner is not None and path.is_file() and path.stat().st_size<=1024*1024:
            value=json.loads(path.read_text(encoding="utf-8"))
            if name=="visual-search":visual_search_report=value
            else:action_report=value
    with ThreadingHTTPServer(("127.0.0.1",port),handler_for(model,report,sequence_report=sequence_report,detector=detector,detector_report=detector_report,ocr=ocr,ocr_report=ocr_report,motion=motion,motion_report=motion_report,expression=expression,expression_report=expression_report,segmenter=segmenter,captioner=captioner,scene_report=scene_report,quality_segmenter=quality_segmenter,digit_runtimes=digit_runtimes,optimization_report=optimization_report,visual_search=visual_search,visual_search_report=visual_search_report,action=action,action_report=action_report)) as server:
        print(f"VisionEdge Digit Lab: http://127.0.0.1:{port}",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
