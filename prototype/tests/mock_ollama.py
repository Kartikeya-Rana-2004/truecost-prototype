"""Minimal stand-in for Ollama's /api/chat and /api/tags, for testing the live path without a model.
It answers like a well-behaved agent: read_context if available, calculate once for math, then finish."""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = json.dumps({"models": [{"name": "qwen2.5-coder:7b", "digest": "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364"}, {"name": "qwen2.5-coder:14b", "digest": "other"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = p["messages"]; user = json.loads(msgs[1]["content"]); tools = user["tools"]; n = sum(m["role"] == "assistant" for m in msgs)
        if "read_context" in tools and n == 0: a = {"action": "read_context"}
        elif "calculate" in tools and not any('"calculate"' in m["content"] for m in msgs if m["role"] == "assistant"): a = {"action": "calculate", "expression": "6*7"}
        else: a = {"action": "finish", "answer": "42"}
        pin = sum(len(m["content"]) for m in msgs) // 4
        out = {"message": {"role": "assistant", "content": json.dumps(a)}, "prompt_eval_count": pin, "eval_count": 20 if p["options"]["num_predict"] > 1 else 1, "done": True}
        b = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
