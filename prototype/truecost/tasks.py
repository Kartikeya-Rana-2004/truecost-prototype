"""Task normalisation and the public view sent to the model (port of prepare/adapters.py and runtime/tools.py)."""
import json

FAMILIES = ["classification", "coding", "extraction", "grounded_qa", "ideation", "math", "summarization", "tabular"]
SOURCES = ["dolly", "govreport", "gsm8k", "humaneval", "mbpp", "tabfact"]
# Source used for a custom (typed-in) task, chosen to match the training data for that family.
DEFAULT_SOURCE = {"classification": "dolly", "extraction": "dolly", "grounded_qa": "dolly", "ideation": "dolly",
                  "math": "gsm8k", "summarization": "govreport", "tabular": "tabfact", "coding": "mbpp"}


def _bool(v):
    return v is True or str(v).strip().lower() == "true"


def normalize(task):
    """Return a clean task dict. Accepts campaign records (string booleans) and custom tasks."""
    family = task["family"]
    if family not in FAMILIES:
        raise ValueError(f"Unsupported family: {family}")
    t = dict(task)
    t["context"] = t.get("context") or ""
    t["tests"] = t.get("tests") or ""
    t["public_tests"] = _bool(t.get("public_tests", False))
    t["source_id"] = t.get("source_id") or DEFAULT_SOURCE[family]
    t.setdefault("task_id", "custom")
    t.setdefault("reference", "")
    # Tests are optional: without them the agent writes a solution and finishes (no run_tests tool).
    return t


def tools_for(task):
    tools = ["finish"]
    if task.get("context"):
        tools.insert(0, "read_context")
    if task["family"] in ("math", "tabular"):
        tools.insert(0, "calculate")
    if task["family"] == "coding":
        tools = ["write_solution", "run_tests", "finish"] if task.get("tests") else ["write_solution", "finish"]
    return tools


def public_task(task):
    return dict(instruction=task["instruction"], context_available=bool(task["context"]),
                context_characters=len(task["context"]), tools=tools_for(task),
                public_tests=task["tests"] if task.get("public_tests") else "")


def public_json(task):
    return json.dumps(public_task(task), ensure_ascii=False)
