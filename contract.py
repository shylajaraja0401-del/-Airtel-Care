"""Part E1, Task 1: Single-source-of-truth extraction contract, prompt builder, strict parser, and checker."""
import json
import math

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "rule": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "rule": "string or null"},
    "product": {"type": "str", "nullable": True, "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "nullable": False,
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "nullable": False,
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "nullable": False, "rule": "boolean"},
    "amount_inr": {
        "type": "number",
        "nullable": True,
        "rule": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text: str) -> str:
    """Remove exclamation marks and collapse repeated whitespace."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    """Build extraction prompt from CONTRACT with optional feedback before MESSAGE:."""
    contract_spec = {
        key: (
            {k: v for k, v in spec.items() if k != "rule"}
        )
        for key, spec in CONTRACT.items()
    }
    parts = [
        "Write only valid JSON following this contract",
        json.dumps(contract_spec),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw: str) -> dict:
    """Strictly parse raw model output as a JSON object without repairing."""
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result: dict) -> list[str]:
    """Check parsed dict against CONTRACT and return a list of problems."""
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue

        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"{key} must not be null")
            continue

        expected_type = spec["type"]
        if expected_type == "str":
            if not isinstance(val, str):
                problems.append(f"{key} must be a string")
        elif expected_type == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(f"{key} must be one of {spec['allowed']}")
        elif expected_type == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key} must be a boolean")
        elif expected_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                problems.append(f"{key} must be a number")

    return problems
