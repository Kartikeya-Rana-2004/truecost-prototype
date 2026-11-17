"""Pre-execution and prefix features. Identical code is used for training and in the app."""
import json
import math
import re

BANDS = ["<=512", "513-2048", "2049-4096", "4097-8192"]
CATEGORICAL = ["family", "source_id", "model"]
TEXT = ["instruction_chars", "context_chars", "instruction_words", "context_words", "context_lines", "tests_chars",
        "has_public_tests", "digit_fraction", "number_count", "question_count", "table_separators", "code_markers", "log_total_chars"]
PRE = CATEGORICAL + ["size_band_ord", "initial_input_tokens"] + TEXT
PREFIX = ["k", "C", "inp", "out", "maxout", "growth", "longout_share"]
STAGED = PRE + PREFIX


def size_band(source_bearing_tokens):
    for boundary, label in [(512, "<=512"), (2048, "513-2048"), (4096, "2049-4096"), (8192, "4097-8192")]:
        if source_bearing_tokens <= boundary:
            return label
    return "rejected"


def text_descriptors(task):
    ins, ctx = task.get("instruction") or "", task.get("context") or ""
    tests = task.get("tests") or "" if task.get("public_tests") else ""
    allt = ins + "\n" + ctx + "\n" + tests
    return dict(instruction_chars=len(ins), context_chars=len(ctx), instruction_words=len(ins.split()), context_words=len(ctx.split()),
                context_lines=len(ctx.splitlines()), tests_chars=len(tests), has_public_tests=int(bool(task.get("public_tests"))),
                digit_fraction=sum(c.isdigit() for c in allt) / max(len(allt), 1), number_count=len(re.findall(r"\d+(?:\.\d+)?", allt)),
                question_count=allt.count("?"), table_separators=allt.count("|"),
                code_markers=sum(allt.count(k) for k in ["def ", "return", "```", "import "]), log_total_chars=math.log1p(len(allt)))


def pre_row(task, model, initial_tokens, band):
    row = dict(family=task["family"], source_id=task["source_id"], model=model,
               size_band_ord=BANDS.index(band), initial_input_tokens=int(initial_tokens))
    row.update(text_descriptors(task))
    return row


def prefix_row(ledger):
    """Features from the first k requests only (ledger = list of {input_tokens, output_tokens})."""
    k = len(ledger); inp = [r["input_tokens"] for r in ledger]; out = [r["output_tokens"] for r in ledger]
    return dict(k=k, C=sum(inp) + sum(out), inp=inp[-1], out=out[-1], maxout=max(out),
                growth=(inp[-1] - inp[-2]) if k > 1 else 0, longout_share=sum(o >= 1000 for o in out) / k)


def admissions_of(task):
    a = task.get("admissions")
    if isinstance(a, str):
        a = json.loads(a)
    return a or {}
