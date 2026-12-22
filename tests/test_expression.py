import base64,io,json,unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from PIL import Image
from visionedge.expression import visible_cues
from visionedge.server import handler_for
class ExpressionTests(unittest.TestCase):
    def test_visible_cues(self):
        self.assertEqual(len(visible_cues({})),6)
        cues=visible_cues({"mouthSmileLeft":.8,"mouthSmileRight":.6,"jawOpen":.1})
        self.assertEqual(cues[0],{"label":"Smile-like mouth movement","score":.7})
    def test_nonfinite(self):
        for cue in visible_cues({"jawOpen":float("nan"),"mouthPucker":2.0}):self.assertTrue(0<=cue["score"]<=1)
class ExpressionApiTests(unittest.TestCase):
    def setUp(self):
        class Fixture:
            def analyze(self,image):return {"face_detected":False,"cues":[],"visible_labels":[],"processing_ms":1.0}
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(None,None,expression=Fixture()))
        self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def post(self,consent):
        buf=io.BytesIO();Image.new("RGB",(30,30),"white").save(buf,format="PNG")
        raw=json.dumps({"image":base64.b64encode(buf.getvalue()).decode(),"consent":consent}).encode()
        return urlopen(Request(self.base+"/api/expression",data=raw,headers={"Content-Type":"application/json"}))
    def test_consent_required(self):
        with self.assertRaises(HTTPError) as err:self.post(False)
        self.assertEqual(err.exception.code,403);err.exception.close()
    def test_consent_valid(self):
        with self.post(True) as r:self.assertFalse(json.load(r)["face_detected"])
    def test_route(self):
        with urlopen(self.base+"/expression") as r:self.assertIn(b"Permission first",r.read())
