"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re

import pandas as pd

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_CHAR_RE = re.compile(r"(.)\1{7,}")


def guard(text: str) -> str:
    """Return the first matching guard decision: empty, too_long, blocked_keyword, repeated_chars, or allow."""
    if not text or not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED_CHAR_RE.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most `max_calls` calls in the half-open window (t - window_seconds, t]."""

    def __init__(self, max_calls: int = 10, window_seconds: float = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps: list[float] = []

    def allow(self, timestamp: float) -> bool:
        """Return True and record timestamp if call is within limit; denied calls are not counted."""
        cutoff = timestamp - self.window_seconds
        self.timestamps = [ts for ts in self.timestamps if ts > cutoff]
        if len(self.timestamps) < self.max_calls:
            self.timestamps.append(timestamp)
            return True
        return False


def main():
    """Evaluate guard() on data/guard_tests.csv and RateLimiter on fixed timestamps."""
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, row in tests_df.iterrows():
        got = guard(row["text"])
        guard_rows.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": got,
            "pass": got == row["expected"],
        })
    pd.DataFrame(guard_rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]
    pd.DataFrame(rate_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Part E3 guard rails and rate limit results written.")


if __name__ == "__main__":
    main()
