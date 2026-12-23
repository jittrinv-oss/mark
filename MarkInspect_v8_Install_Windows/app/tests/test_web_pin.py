"""Web PIN (HTTP Basic Auth) for web_app / web_sharp."""
import base64
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import web_app as W


class WebPinTests(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("MARKINSPECT_PIN")

    def tearDown(self):
        if self._old is None:
            os.environ.pop("MARKINSPECT_PIN", None)
        else:
            os.environ["MARKINSPECT_PIN"] = self._old

    def _hdr(self, pw):
        return {"Authorization": "Basic " + base64.b64encode(f"op:{pw}".encode()).decode()}

    def test_pin_check(self):
        self.assertTrue(W.pin_ok({}, ""))                      # ไม่ตั้ง PIN = เหมือนเดิม
        self.assertFalse(W.pin_ok({}, "1234"))
        self.assertFalse(W.pin_ok(self._hdr("0000"), "1234"))
        self.assertTrue(W.pin_ok(self._hdr("1234"), "1234"))
        self.assertFalse(W.pin_ok({"Authorization": "Basic !!!"}, "1234"))

    def _get(self, port, headers=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/", headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            e.close()
            return e.code

    def test_server_requires_pin_for_web_app_and_web_sharp(self):
        import web_sharp as WS
        os.environ["MARKINSPECT_PIN"] = "2468"
        for handler in (W.Handler, WS.Handler):
            with self.subTest(handler=handler.__module__):
                srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    self.assertEqual(self._get(port), 401)
                    self.assertEqual(self._get(port, self._hdr("1111")), 401)
                    self.assertEqual(self._get(port, self._hdr("2468")), 200)
                finally:
                    srv.shutdown()
                    srv.server_close()


if __name__ == "__main__":
    unittest.main()
