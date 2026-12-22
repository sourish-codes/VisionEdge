import base64,io,json,math,unittest
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from PIL import Image
from visionedge.motion import landmarks,classification
from visionedge.server import handler_for

class MotionTests(unittest.TestCase):
    def test_landmark_visibility(self):
        self.assertEqual(landmarks([SimpleNamespace(x=.2,y=.3,visibility=.8)],True),[[.2,.3,.8]])
        self.assertEqual(landmarks([SimpleNamespace(x=math.nan,y=0)],True),[None])
    def test_classification(self):
        self.assertEqual(classification([]),{"label":"Unknown","score":0.0})
        self.assertEqual(classification([SimpleNamespace(category_name="Thumb_Up",score=.8)]),{"label":"Thumb_Up","score":.8})
class MotionApiTests(unittest.TestCase):
    def setUp(self):
        class Fixture:
            def analyze(self,image,mode,mask):
                return {"poses":[],"hands":[],"foreground_mask":None,"processing_ms":1.0,"mode":mode}
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(None,None,motion=Fixture()))
        self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def test_route(self):
        with urlopen(self.base+"/motion") as r:self.assertIn(b"Motion workspace",r.read())
        with urlopen(self.base+"/api/status") as r:self.assertTrue(json.load(r)["motion_ready"])
    def test_valid_frame(self):
        b=io.BytesIO();Image.new("RGB",(48,48),"white").save(b,format="PNG")
        raw=json.dumps({"image":base64.b64encode(b.getvalue()).decode(),"mode":"pose","mask":True}).encode()
        with urlopen(Request(self.base+"/api/motion",data=raw,headers={"Content-Type":"application/json"})) as r:self.assertEqual(json.load(r)["mode"],"pose")
    def test_bad_input(self):
        with self.assertRaises(HTTPError) as e:urlopen(Request(self.base+"/api/motion",data=b'{"image":"bad","mode":"unsupported"}',headers={"Content-Type":"application/json"}))
        self.assertEqual(e.exception.code,400);e.exception.close()
