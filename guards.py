import os
import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed = []

    def allow(self, timestamp):
        recent = [t for t in self.allowed if timestamp - self.window < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    rows = []
    for _, r in tests.iterrows():
        got = guard(r["text"])
        rows.append((r["test_id"], r["expected"], got, got == r["expected"]))
    pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"]).to_csv(
        "outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([(i, t, limiter.allow(t)) for i, t in enumerate(stamps)],
                 columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False)
    print(open("outputs/guard_results.csv").read())
    print(open("outputs/rate_limit_results.csv").read())


if __name__ == "__main__":
    main()
