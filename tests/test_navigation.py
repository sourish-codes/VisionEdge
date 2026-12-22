from pathlib import Path
from html.parser import HTMLParser
import unittest

WEB = Path(__file__).resolve().parents[1] / "web"
LABS = [("/digit", "index.html"), ("/number", "number.html"),
        ("/objects", "objects.html"), ("/text", "text.html"),
        ("/motion", "motion.html"), ("/expression", "expression.html"),
        ("/scene", "scene.html"), ("/visual-search", "visual-search.html"),
        ("/action", "action.html")]
class HeaderLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nav = None
        self.links = {}
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "nav":
            self.nav = attrs.get("aria-label")
            self.links[self.nav] = []
        if tag == "a" and self.nav:
            self.links[self.nav].append((attrs["href"], attrs.get("aria-current")))
    def handle_endtag(self, tag):
        if tag == "nav":
            self.nav = None

class NavigationTests(unittest.TestCase):
    def test_identical_header_routes_and_active_lab(self):
        for route, filename in LABS + [("/evaluation", "evaluation.html")]:
            with self.subTest(route=route):
                page = (WEB / filename).read_text(encoding="utf-8")
                self.assertIn('class="workspace-header"', page)
                parser = HeaderLinks()
                parser.feed(page)
                self.assertEqual(parser.links["Main navigation"], [
                    ("/", None), ("/digit", "page" if route != "/evaluation" else None),
                    ("/evaluation", "page" if route == "/evaluation" else None)])
                if route == "/evaluation":
                    self.assertNotIn("VisionEdge labs", parser.links)
                    self.assertNotIn('class="workspace-header-labs"', page)
                else:
                    self.assertEqual(parser.links["VisionEdge labs"], [
                        (path, "page" if route == path else None) for path, _ in LABS])
    def test_reduced_motion_and_nonblocking_transition(self):
        css = (WEB / "style.css").read_text(encoding="utf-8")
        self.assertIn("view-transition-name:workspace-header", css)
        self.assertIn("::view-transition{pointer-events:none}", css)
        self.assertIn("prefers-reduced-motion:reduce", css)
        self.assertIn("scrollbar-gutter:stable", css)
