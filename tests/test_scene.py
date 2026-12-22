import base64,io,json,unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from PIL import Image
import numpy as np
from visionedge.scene import regions
from visionedge.server import handler_for
class SceneTests(unittest.TestCase):
    def test_regions(self):
        result=regions(np.array([[0,12],[12,12]],dtype=np.uint8))
        self.assertEqual(result[0]["label"],"dog");self.assertEqual(result[0]["coverage"],.75)
        self.assertAlmostEqual(sum(r["coverage"] for r in result),1.0)
class SceneApiTests(unittest.TestCase):
    def setUp(self):
        class Seg:
            def segment(self,im):return {"regions":[],"color_mask":"fixture","processing_ms":1.0}
        class VLM:
            def describe(self,im):return {"caption":"Fixture","processing_ms":1.0}
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(None,None,segmenter=Seg(),captioner=VLM()))
        self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def post(self,path,invalid=False):
        buf=io.BytesIO();Image.new("RGB",(20,20),"white").save(buf,format="PNG")
        body=json.dumps({"image":"bad" if invalid else base64.b64encode(buf.getvalue()).decode()}).encode()
        return urlopen(Request(self.base+path,data=body,headers={"Content-Type":"application/json"}))
    def test_scene_page(self):
        with urlopen(self.base+"/scene") as r:self.assertIn(b"Semantic coverage",r.read())
    def test_segment(self):
        with self.post("/api/segment") as r:self.assertIn("color_mask",json.load(r))
    def test_caption(self):
        with self.post("/api/caption") as r:self.assertEqual(json.load(r)["caption"],"Fixture")
    def test_malformed(self):
        with self.assertRaises(HTTPError) as e:self.post("/api/segment",True)
        self.assertEqual(e.exception.code,400);e.exception.close()
