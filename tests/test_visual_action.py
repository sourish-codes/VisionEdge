import base64,io,json,unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen,Request
from urllib.error import HTTPError
import numpy as np
from PIL import Image
from visionedge.visual_search import unit_vector,cosine
from visionedge.video_action import validate_clip
from visionedge.server import handler_for
class VisualActionTests(unittest.TestCase):
    def test_cosine(self):
        a=np.zeros(384,dtype=np.float32);a[1]=2;b=np.zeros(384,dtype=np.float32);b[2]=3
        self.assertAlmostEqual(cosine(a,a),1);self.assertAlmostEqual(cosine(a,b),0);self.assertAlmostEqual(cosine(a,-a),-1)
    def test_bad_embedding(self):
        with self.assertRaises(ValueError):unit_vector(np.zeros(384))
        with self.assertRaises(ValueError):unit_vector(np.zeros(200))
    def test_clips(self):
        self.assertEqual(validate_clip([Image.new("RGB",(16,16)) for _ in range(16)]),(16,16))
        with self.assertRaises(ValueError):validate_clip([Image.new("RGB",(16,16))])
        with self.assertRaises(ValueError):validate_clip([Image.new("RGB",(300,16)) for _ in range(16)])
class VisualActionApiTests(unittest.TestCase):
    def setUp(self):
        class Visual:
            def embed(self,image):return {"embedding":[1.0]+[0.0]*383,"dimensions":384,"processing_ms":1.0}
        class Action:
            def predict(self,frames):return {"predictions":[{"label":"fixture","score":.5}],"frames":len(frames),"processing_ms":1.0}
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(None,None,visual_search=Visual(),action=Action()))
        self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
        b=io.BytesIO();Image.new("RGB",(24,24),"white").save(b,format="PNG");self.frame=base64.b64encode(b.getvalue()).decode()
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def post(self,path,payload):
        return urlopen(Request(self.base+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"}))
    def test_visual_embed(self):
        with self.post("/api/embed",{"image":self.frame}) as r:self.assertEqual(json.load(r)["dimensions"],384)
    def test_action_clip(self):
        with self.post("/api/action",{"frames":[self.frame]*16}) as r:self.assertEqual(json.load(r)["frames"],16)
    def test_too_few_frames(self):
        with self.assertRaises(HTTPError) as e:self.post("/api/action",{"frames":[self.frame]})
        self.assertEqual(e.exception.code,400);e.exception.close()
    def test_routes(self):
        with urlopen(self.base+"/visual-search") as r:self.assertIn(b"Ranked gallery",r.read())
        with urlopen(self.base+"/action") as r:self.assertIn(b"Ranked activities",r.read())
