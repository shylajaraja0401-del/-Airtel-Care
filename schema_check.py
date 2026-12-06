"""Part A, Task 4: Schema definition and record validator."""
import math
from collections import Counter

import pandas as pd

MISSING_VALUES = {"", "NA", "null", "None"}

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    """Safely parse a value as int without raising; return None on failure."""
    if isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """Safely parse a value as finite float without raising; return None on failure."""
    if isinstance(value, bool):
        return None
    try:
        parsed = float(str(value).strip())
        return parsed if math.isfinite(parsed) else None
    except (ValueError, TypeError):
        return None


def _is_missing_value(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() in MISSING_VALUES


def validate_record(record, schema):
    """Validate a single record dict against `schema` without normalising values.

    Returns a list of (field, rule) violation tuples.
    """
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)
        if _is_missing_value(raw_val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        if expected_type == "int":
            typed_val = safe_int(raw_val)
            if typed_val is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            typed_val = safe_float(raw_val)
            if typed_val is None:
                violations.append((field, "type"))
                continue
        else:
            typed_val = str(raw_val)

        if "min" in rules and typed_val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and typed_val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and str(raw_val) not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def validate_dataframe(df: pd.DataFrame, stage: str, schema=SCHEMA) -> list[dict]:
    """Validate every row of `df` and return report rows for `stage`."""
    pair_counts = Counter()
    rows_with_any_violation = 0

    for record in df.to_dict(orient="records"):
        v_list = validate_record(record, schema)
        if v_list:
            rows_with_any_violation += 1
            for pair in v_list:
                pair_counts[pair] += 1

    report_rows = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(pair_counts.items())
    ]
    report_rows.append(
        {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_any_violation,
        }
    )
    return report_rows
