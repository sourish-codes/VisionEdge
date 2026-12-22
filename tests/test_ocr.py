from PIL import Image,ImageDraw
import unittest
from visionedge.ocr import preprocess_line,prepared
from tempfile import TemporaryDirectory
class OCRTests(unittest.TestCase):
    def test_blank(self):
        with self.assertRaises(ValueError): preprocess_line(Image.new("RGB",(400,60),"white"))
    def test_small(self):
        with self.assertRaises(ValueError): preprocess_line(Image.new("RGB",(3,3),"white"))
    def test_preserve(self):
        im=Image.new("L",(240,50),255); ImageDraw.Draw(im).line((10,10,60,30),fill=0,width=3)
        result=preprocess_line(im)
        self.assertEqual(result.mode,"RGB"); self.assertEqual(result.size,im.size)
    def test_missing(self):
        with TemporaryDirectory() as temp: self.assertFalse(prepared(temp))

class OCRApiTests(unittest.TestCase):
    def setUp(self):
        from http.server import ThreadingHTTPServer
        from threading import Thread
        from visionedge.server import handler_for
        class FakeOCR:
            def recognize(self,image):
                preprocess_line(image)
                return {"text":"Hello","processing_ms":1.0,"model":"fixture"}
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(None,None,ocr=FakeOCR()))
        self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def test_web_and_api(self):
        import io,base64,json
        from urllib.request import urlopen,Request
        with urlopen(self.base+"/text") as r:self.assertIn(b"Recognized text",r.read())
        with urlopen(self.base+"/api/status") as r:self.assertTrue(json.load(r)["ocr_ready"])
        im=Image.new("RGB",(240,80),"white");ImageDraw.Draw(im).text((10,10),"Hello",fill="black")
        buf=io.BytesIO();im.save(buf,format="PNG")
        body=json.dumps({"image":base64.b64encode(buf.getvalue()).decode()}).encode()
        with urlopen(Request(self.base+"/api/ocr",data=body,headers={"Content-Type":"application/json"})) as r:self.assertEqual(json.load(r)["text"],"Hello")
    def test_invalid_image(self):
        from urllib.request import urlopen,Request
        from urllib.error import HTTPError
        with self.assertRaises(HTTPError) as err:urlopen(Request(self.base+"/api/ocr",data=b'{"image":"bad"}',headers={"Content-Type":"application/json"}))
        self.assertEqual(err.exception.code,400)
