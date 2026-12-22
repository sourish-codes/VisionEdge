import json,unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen,Request
from urllib.error import HTTPError
import numpy as np
import torch
from visionedge.server import handler_for
from visionedge.model import DigitCNN
class RuntimeApiTests(unittest.TestCase):
    def setUp(self):
        class Fixture:
            paths={"onnx-fp32":"fixture"}
            def predict(self,engine,x):
                logits=np.zeros((1,10),dtype=np.float32);logits[0,7]=10
                return logits
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(DigitCNN().eval(),None,digit_runtimes=Fixture()))
        self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def predict(self,engine):
        a=np.zeros((56,56),dtype=np.uint8);a[10:45,20:25]=255
        body=json.dumps({"pixels":a.flatten().tolist(),"engine":engine}).encode()
        return urlopen(Request(self.base+"/api/predict",data=body,headers={"Content-Type":"application/json"}))
    def test_engine_selected(self):
        with self.predict("onnx-fp32") as r:
            result=json.load(r);self.assertEqual(result["digit"],7);self.assertEqual(result["engine"],"onnx-fp32")
    def test_unsupported_engine_rejected(self):
        with self.assertRaises(HTTPError) as e:self.predict("not-supported")
        self.assertEqual(e.exception.code,400);e.exception.close()
    def test_evaluation_route(self):
        with urlopen(self.base+"/evaluation") as r:self.assertIn(b"Runtime",r.read())
