"""Model transports: live Ollama, and replay of recorded campaign responses."""
import json
import os
import urllib.request


class OllamaTransport:
    def __init__(self, url="http://127.0.0.1:11434", timeout=480):
        self.url, self.timeout = url.rstrip("/"), timeout

    def __call__(self, payload, index):
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            value = json.load(r)
        if "prompt_eval_count" not in value or "eval_count" not in value:
            raise RuntimeError("Ollama response is missing token counters")
        return value

    def models(self):
        """Installed models as {name: digest}."""
        with urllib.request.urlopen(self.url + "/api/tags", timeout=5) as r:
            return {m["name"]: m.get("digest", "") for m in json.load(r).get("models", [])}


class ReplayTransport:
    """Serves the recorded raw responses of one campaign run, in order.

    If check_requests is True, every outgoing payload's messages must equal the recorded request,
    which proves the ported controller reproduces the campaign conversation exactly.
    """
    def __init__(self, run_dir, check_requests=True):
        self.run_dir, self.check = run_dir, check_requests
        self.mismatch = None

    def __call__(self, payload, index):
        d = os.path.join(self.run_dir, f"request-{index:02d}")
        if not os.path.isdir(d):
            raise RuntimeError(f"No recorded response for request {index}")
        if self.check and self.mismatch is None:
            rec = json.load(open(os.path.join(d, "request.json")))
            if rec["messages"] != payload["messages"] or rec["options"] != payload["options"]:
                self.mismatch = index
        return json.load(open(os.path.join(d, "raw.json")))
