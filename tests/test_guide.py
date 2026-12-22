"""Guide links and dedicated local route."""
import unittest, threading
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from urllib.request import urlopen
from visionedge.server import handler_for

class GuideParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.cards=[]
        self.group_names=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=="a": self.links.append((attrs.get("href"),attrs.get("class","")))
        if tag=="details" and attrs.get("class")=="guide-card":
            self.cards.append(attrs.get("id"))
            self.group_names.append(attrs.get("name"))

class GuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(None,None))
        cls.worker=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.worker.start()
        cls.base=f"http://127.0.0.1:{cls.server.server_port}"
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()
    def page(self,path):
        with urlopen(self.base+path,timeout=5) as response:
            self.assertEqual(response.status,200)
            self.assertIn("text/html",response.headers["Content-Type"])
            parser=GuideParser()
            parser.feed(response.read().decode())
            return parser
    def test_corner_shortcut_on_every_existing_page(self):
        for path in ["/","/digit","/number","/objects","/text","/motion","/expression","/scene","/visual-search","/action","/evaluation"]:
            with self.subTest(path=path):
                self.assertEqual(self.page(path).links.count(("/guide","guide-shortcut")),1)
    def test_guide_contains_nine_instructions_and_links(self):
        page=self.page("/guide")
        paths=["/digit","/number","/objects","/text","/motion","/expression","/scene","/visual-search","/action"]
        self.assertEqual(page.cards,["guide-"+path[1:] for path in paths])
        self.assertEqual(page.group_names,["guide-labs"]*9)
        self.assertEqual([href for href,cls in page.links if "guide-open" in cls],paths)
        self.assertNotIn(("/guide","guide-shortcut"),page.links)
