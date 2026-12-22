import gzip
import json
import struct
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import urlopen,Request
from urllib.error import HTTPError
import numpy as np
import torch
from visionedge.data import _decode
from visionedge.model import DigitCNN
from visionedge.preprocess import normalize
from visionedge.train import classification_metrics
from visionedge.server import handler_for

class CoreTests(unittest.TestCase):
    def test_model_output(self):
        self.assertEqual(tuple(DigitCNN()(torch.zeros(2,1,28,28)).shape),(2,10))
    def test_idx_parser(self):
        blob=gzip.compress(struct.pack(">IIII",2051,1,28,28)+bytes(784))
        self.assertEqual(_decode(blob,2051,1).shape,(1,28,28))
    def test_bad_idx(self):
        with self.assertRaises(ValueError):
            _decode(gzip.compress(struct.pack(">II",2049,1)+bytes([12])),2049,1)
    def test_decode_wrong_length(self):
        with self.assertRaises(ValueError):
            _decode(gzip.compress(struct.pack(">IIII",2051,1,28,28)+bytes(1)),2051,1)
    def test_blank(self):
        with self.assertRaises(ValueError):normalize(np.zeros((56,56)))
    def test_centering(self):
        a=np.zeros((56,56));a[3:35,3:9]=255
        output=normalize(a)
        self.assertEqual(tuple(output.shape),(1,1,28,28));self.assertTrue(float(output.max())<=1)
        mass=output[0,0];ys,xs=torch.meshgrid(torch.arange(28),torch.arange(28),indexing="ij")
        self.assertLess(abs(float((xs*mass).sum()/mass.sum())-13.5),1)
    def test_range(self):
        with self.assertRaises(ValueError):normalize(np.full((56,56),256))
    def test_metrics(self):
        m=classification_metrics(np.eye(10,dtype=int));self.assertEqual(m["accuracy"],1);self.assertEqual(m["macro_f1"],1)

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model=DigitCNN().eval()
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(model,None))
        cls.worker=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.worker.start()
        cls.base=f"http://127.0.0.1:{cls.server.server_port}"
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.worker.join();cls.server.server_close()
    def post(self,pixels,headers=None):
        return urlopen(Request(self.base+"/api/predict",data=json.dumps({"pixels":pixels}).encode(),headers={"Content-Type":"application/json",**(headers or {})}),timeout=5)
    def test_ui_and_status(self):
        with urlopen(self.base) as r:self.assertIn(b"VisionEdge",r.read())
        with urlopen(self.base+"/api/status") as r:self.assertTrue(json.load(r)["ready"])
    def test_predict(self):
        a=np.zeros((56,56),dtype=np.uint8);a[10:45,20:25]=255
        with self.post(a.flatten().tolist()) as r:result=json.load(r)
        self.assertTrue(0<=result["digit"]<=9);self.assertAlmostEqual(sum(result["scores"]),1,places=5)
    def test_bad_request(self):
        with self.assertRaises(HTTPError) as error:self.post([0]*3136)
        self.assertEqual(error.exception.code,400);error.exception.close()
    def test_number_page_and_endpoint(self):
        with urlopen(self.base+"/number",timeout=5) as response:
            self.assertIn(b"Number recognition",response.read())
        a=np.zeros((72,224),dtype=np.uint8)
        a[12:60,20:27]=255;a[10:56,60:68]=255
        request=Request(self.base+"/api/number",data=json.dumps({"pixels":a.flatten().tolist()}).encode(),headers={"Content-Type":"application/json"})
        with urlopen(request,timeout=5) as response:result=json.load(response)
        self.assertEqual(result["count"],2)
        self.assertEqual(len(result["number"]),2)
        self.assertEqual(len(result["digits"]),2)
    def test_number_blank(self):
        request=Request(self.base+"/api/number",data=json.dumps({"pixels":[0]*16128}).encode(),headers={"Content-Type":"application/json"})
        with self.assertRaises(HTTPError) as error:urlopen(request,timeout=5)
        self.assertEqual(error.exception.code,400);error.exception.close()
    def test_foreign_origin(self):
        with self.assertRaises(HTTPError) as error:self.post([0]*3136,{"Origin":"https://example.com"})
        self.assertEqual(error.exception.code,403);error.exception.close()

if __name__=="__main__":unittest.main()
