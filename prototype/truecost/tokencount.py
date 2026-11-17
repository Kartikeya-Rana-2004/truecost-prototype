"""Pre-execution token counts: initial prompt tokens and source-bearing tokens (prompt + context), as the campaign
admitted tasks. Methods in order of preference; each result says which one was used.

  campaign   stored admission counts for campaign tasks (exact, from the pinned tokenizer)
  tokenizer  the pinned Qwen2.5 tokenizer.json with ChatML (exact; place the file at artifacts/tokenizer.json)
  probe      a one-token Ollama request per count (exact for the local model; its tokens are reported separately)
  estimate   linear fit on bytes from the 3,000 campaign tasks (initial: mean error 3%; context: 6-17% by source)
"""
import json
import os

from .controller import initial_messages, request_payload
from .features import admissions_of, size_band
from .tasks import public_json

# Fitted on campaign admissions (see README): initial tokens vs user-message bytes; extra context tokens vs context bytes.
_INITIAL = (60.8766, 0.2936)
_CONTEXT = {"dolly": (25.4372, 0.2272), "govreport": (408.977, 0.1804), "tabfact": (65.9003, 0.4483)}
_CONTEXT_DEFAULT = (25.4372, 0.2272)


def _source_messages(task):
    msgs = initial_messages(task, "v1")
    if task["context"]:
        msgs = msgs + [{"role": "assistant", "content": '{"action":"read_context"}'},
                       {"role": "user", "content": "Tool observation:\n" + task["context"]}]
    return msgs


def _chatml(messages):
    return "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n"


class TokenCounter:
    def __init__(self, tokenizer_path=None, transport=None):
        self.tok = None
        if tokenizer_path and os.path.exists(tokenizer_path):
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(tokenizer_path)
        self.transport = transport

    def count(self, task, model, allow_probe=False):
        adm = admissions_of(task).get(model)
        if adm:  # campaign task: use its frozen admission record
            return dict(method="campaign", initial=int(adm["initial_tokens"]), source_bearing=int(adm["source_bearing_tokens"]),
                        size_band=adm["size_band"], probe_tokens=0)
        if self.tok is not None:
            n = lambda m: len(self.tok.encode(_chatml(m), add_special_tokens=False).ids)
            a, b = n(initial_messages(task, "v1")), n(_source_messages(task))
            return dict(method="tokenizer", initial=a, source_bearing=b, size_band=size_band(b), probe_tokens=0)
        if allow_probe and self.transport is not None:
            used = 0; counts = []
            for msgs in ([initial_messages(task, "v1")] + ([_source_messages(task)] if task["context"] else [])):
                p = request_payload(model, msgs, 440); p["options"]["num_predict"] = 1; p.pop("format", None)
                v = self.transport(p, 0); counts.append(int(v["prompt_eval_count"])); used += int(v["prompt_eval_count"]) + int(v.get("eval_count", 0))
            a = counts[0]; b = counts[-1]
            return dict(method="probe", initial=a, source_bearing=b, size_band=size_band(b), probe_tokens=used)
        a = round(_INITIAL[0] + _INITIAL[1] * len(public_json(task).encode()))
        c0, c1 = _CONTEXT.get(task["source_id"], _CONTEXT_DEFAULT)
        b = a + (round(c0 + c1 * len(task["context"].encode())) if task["context"] else 0)
        return dict(method="estimate", initial=int(a), source_bearing=int(b), size_band=size_band(b), probe_tokens=0)
