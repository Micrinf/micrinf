#!/usr/bin/env python3
"""OpenAI chat-completions relay that serves n > 1 by sending n requests with n = 1 to the upstream server
(micrinf accepts only n = 1) and merging their choices and usage. Non-streaming only (what LightEval / LiteLLM send).
usage: nproxy.py [listen_port] [upstream_base]   (default 8490, http://127.0.0.1:8484)"""
import json, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8490
UP = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8484"
POOL = ThreadPoolExecutor(max_workers=256)
LOG = threading.Lock()


def post(path, body):
    req = urllib.request.Request(UP + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=10 ** 6) as r:
        return json.loads(r.read())


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        try:
            with urllib.request.urlopen(UP + self.path, timeout=60) as r:
                self.reply(r.status, json.loads(r.read()))
        except Exception as e:
            self.reply(502, {"error": {"message": str(e)}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        n = int(body.pop("n", 1) or 1)
        body["n"] = 1
        body.pop("stream", None)
        try:
            outs = list(POOL.map(lambda _: post(self.path, dict(body)), range(n)))
        except urllib.error.HTTPError as e:
            self.reply(e.code, json.loads(e.read() or b"{}"))
            return
        except Exception as e:
            self.reply(502, {"error": {"message": str(e)}})
            return
        res = outs[0]
        res["choices"] = [dict(o["choices"][0], index=i) for i, o in enumerate(outs)]
        u = {}
        for o in outs:
            for k, v in (o.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    u[k] = u.get(k, 0) + v
        res["usage"] = u
        with LOG:
            toks = [o.get("usage", {}).get("completion_tokens") for o in outs]
            fins = [o["choices"][0].get("finish_reason") for o in outs]
            print(json.dumps({"n": n, "completion_tokens": toks, "finish": fins}), flush=True)
        self.reply(200, res)


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
