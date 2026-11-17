"""Bounded six-request controller: a faithful port of the campaign's runtime/worker.py.

Two variants:
  v1    the exact campaign controller (its system prompt asks for an "expression string" field,
        which leads the 7B model to send `expression_string`; the calculator only reads `expression`).
  fixed the same controller with an explicit JSON schema in the prompt, and a calculator that also
        accepts `expression_string`. Its token usage has NOT been calibrated against the campaign.

run_attempt() is a generator that yields one event per model request, then a final report.
"""
import json
import os
import re
try:
    import resource  # Unix only; on Windows the output-size limit is skipped
except ImportError:
    resource = None
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

from .tasks import public_json, tools_for
from .tools import bounded_observation, calculate

SYSTEM_V1 = ('Return one JSON object with action, answer, code and expression string fields. Use only listed actions. '
             'Read available context before finishing. For coding, write the complete solution.py source, run_tests, '
             'observe results, then finish. Preserve supplied tests. Never use networks. Answer accurately.')
SYSTEM_FIXED = ('Return one JSON object with exactly these keys: "action", "answer", "code", "expression". '
                'Use only listed actions. Read available context before finishing. For calculate, put the arithmetic '
                'in "expression". For coding, write the complete solution.py source, run_tests, observe results, then finish. '
                'Preserve supplied tests. Never use networks. Answer accurately.')
CONTROLLERS = {"v1": SYSTEM_V1, "fixed": SYSTEM_FIXED}
MAX_REQUESTS, NUM_CTX, NUM_PREDICT = 6, 16384, 1024


def initial_messages(task, controller="v1"):
    return [dict(role="system", content=CONTROLLERS[controller]), dict(role="user", content=public_json(task))]


def request_payload(model, messages, seed):
    return dict(model=model, messages=messages, stream=False, format="json", keep_alive="30m",
                options=dict(num_ctx=NUM_CTX, num_predict=NUM_PREDICT, temperature=0, seed=seed, top_p=.9, top_k=40, repeat_penalty=1.0))


def quality(task, answer, code_passed):
    """Campaign quality rule (strict numeric_exact for math), plus a lenient diagnostic for math."""
    f = task["family"]; ref = str(task.get("reference", ""))
    norm = lambda s: " ".join(str(s).strip().casefold().split())
    if f == "coding":
        if not task.get("tests"):
            return dict(quality_metric="none", quality_check_passed=None)
        return dict(quality_metric="supplied_checks", quality_check_passed=bool(code_passed))
    if not ref.strip() and f != "coding":
        return dict(quality_metric="none", quality_check_passed=None)
    if f == "math":
        def number(s):
            try: return float(s.replace(",", "").strip())
            except ValueError: return None
        a, b = number(answer), number(ref)
        nums = re.findall(r"-?\d[\d,]*\.?\d*", answer or "")
        last = float(nums[-1].replace(",", "")) if nums else None
        return dict(quality_metric="numeric_exact", quality_check_passed=a is not None and b is not None and a == b,
                    lenient_last_number_passed=last is not None and b is not None and last == b)
    if f == "tabular":
        return dict(quality_metric="canonical_label", quality_check_passed=norm(answer) == norm(ref),
                    format_compliant=norm(answer) in ("entailed", "refuted"))
    tok = lambda s: re.findall(r"\w+", s.casefold())
    a, b = Counter(tok(answer)), Counter(tok(ref)); common = sum((a & b).values())
    score = 2 * common / (sum(a.values()) + sum(b.values())) if a and b else 0
    return dict(quality_metric="reference_token_f1_diagnostic", quality_score=score, quality_check_passed=None)


class SubprocessCodeRunner:
    """Runs supplied tests against the model's solution.py in a throwaway directory.

    The campaign used an Apptainer container with networking disabled. On a Mac we use a separate
    Python process with a time limit, an output cap and a scrubbed environment. It does NOT block
    network access, so only run tasks whose tests you trust.
    """
    def __init__(self, timeout=30, python=None):
        self.timeout, self.python = timeout, python or sys.executable

    def run(self, solution_code, tests):
        with tempfile.TemporaryDirectory(prefix="truecost-case-") as d:
            open(os.path.join(d, "solution.py"), "w").write(solution_code)
            open(os.path.join(d, "test_solution.py"), "w").write(tests)
            env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "HOME": d}
            if os.name == "nt":  # Windows needs SYSTEMROOT for Python to start; PATH stays minimal
                env = {"PATH": os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\System32", "PYTHONDONTWRITEBYTECODE": "1",
                       "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"), "USERPROFILE": d, "TEMP": d, "TMP": d}
            def limits():
                resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024 * 1024, 2 * 1024 * 1024))
            try:
                p = subprocess.run([self.python, "-B", "test_solution.py"], cwd=d, env=env, capture_output=True,
                                   timeout=self.timeout, preexec_fn=limits if resource is not None else None)
                return dict(started=True, passed=p.returncode == 0, returncode=p.returncode, timed_out=False)
            except subprocess.TimeoutExpired:
                return dict(started=True, passed=False, returncode=None, timed_out=True)


def run_attempt(task, model, transport, controller="v1", seed=440, code_runner=None, attempt_seconds=1800, stop=None):
    """Yield {'type': 'request', ...} for each model request, then {'type': 'report', ...}.

    Faithful to the campaign worker: same messages, actions, observations, termination rules and
    256-byte observation cap. Tool code runs through `code_runner` instead of Apptainer.
    `stop` (optional, not in the campaign): called after each request event has been consumed; if it returns True,
    no further request is sent and the run ends with termination "stopped_at_budget".
    """
    code_runner = code_runner or SubprocessCodeRunner()
    started = time.monotonic(); deadline = started + attempt_seconds
    messages = initial_messages(task, controller)
    policy = tools_for(task)
    ledger, termination, answer = [], "request_limit", ""
    context_read = not task["context"]; tested = passed = written = False
    solution = None; source_bearing = None
    last_output = ""  # display only: the agent's latest answer text or calculator result, for runs that never finish
    for index in range(1, MAX_REQUESTS + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("Attempt deadline exceeded")
        payload = request_payload(model, messages, seed)
        value = transport(payload, index)
        content = value["message"]["content"]
        row = dict(index=index, input_tokens=int(value["prompt_eval_count"]), output_tokens=int(value["eval_count"]))
        ledger.append(row)
        if source_bearing is None and context_read:
            source_bearing = row["input_tokens"]
        messages.append(dict(role="assistant", content=content))
        try: action = json.loads(content)
        except (json.JSONDecodeError, TypeError): action = {}
        if not isinstance(action, dict): action = {}
        name = action.get("action"); observation = "Unsupported action; use listed actions."
        if isinstance(action.get("answer"), (str, int, float)) and str(action.get("answer")).strip():
            last_output = str(action["answer"]).strip()
        if name == "finish" and context_read and (task["family"] != "coding" or tested or (not task["tests"] and written)):
            answer = str(action.get("answer", "")); termination = "completed"
        elif name == "finish":
            observation = "Read context and run required tests before finish."
        elif name == "read_context" and name in policy:
            if context_read: observation = "Context already supplied; use it from history."
            else: observation = task["context"]; context_read = True
        elif name == "calculate" and name in policy:
            expr = action.get("expression", "")
            if controller == "fixed" and not expr:
                expr = action.get("expression_string", "")
            try:
                observation = calculate(str(expr))
                if not last_output or last_output.startswith("Calculator result: "):
                    last_output = f"Calculator result: {expr} = {observation}"
            except ValueError as error: observation = str(error)
        elif name == "write_solution" and name in policy:
            code = action.get("code", "")
            if not isinstance(code, str) or len(code.encode()) > 16384: observation = "Code size exceeds declared cap."
            else:
                solution = code; written = True; tested = False; passed = False
                # Campaign tasks always had tests. Without tests there is nothing to run, so do not ask for it.
                observation = "Solution written. Run tests." if task["tests"] else "Solution written. No tests were supplied; finish when ready."
        elif name == "run_tests" and name in policy:
            if not written: observation = "Write solution first."
            else:
                result = code_runner.run(solution, task["tests"])
                if not result["started"]: raise RuntimeError("Coding harness did not start")
                passed = result["passed"]; tested = True
                observation = "Tests passed." if passed else "Tests failed or timed out."
        cumulative = sum(r["input_tokens"] + r["output_tokens"] for r in ledger)
        event = dict(type="request", index=index, input_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
                     cumulative_tokens=cumulative, action=name, raw_action=content[:400],
                     observation=None if termination == "completed" else observation[:200],
                     terminated=termination == "completed", ledger=list(ledger))
        if termination == "completed":
            yield event; break
        if name != "read_context" or observation != task["context"]:
            bounded_observation(observation, 256)
        messages.append(dict(role="user", content="Tool observation:\n" + observation))
        yield event
        if stop is not None and index < MAX_REQUESTS and stop():
            termination = "stopped_at_budget"; break
    if not context_read:
        answer = ""
    report = dict(type="report", task_id=task.get("task_id"), family=task["family"], model=model, controller=controller, seed=seed,
                  termination=termination, requests=len(ledger),
                  input_tokens=sum(r["input_tokens"] for r in ledger), output_tokens=sum(r["output_tokens"] for r in ledger),
                  initial_input_tokens=ledger[0]["input_tokens"], source_bearing_input_tokens=source_bearing,
                  wall_seconds=time.monotonic() - started, answer=answer, ledger=ledger, telemetry_complete=True,
                  solution=solution, last_output=last_output if not answer else "")
    report["total_tokens"] = report["input_tokens"] + report["output_tokens"]
    report.update(quality(task, answer, passed))
    yield report
