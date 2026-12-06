"""Part A, Task 2: Ingest support tickets from the paginated, rate-limited MockTicketAPI."""
import json
import os
import re
import time

import requests

from mock_api import MockTicketAPI


def _parse_retry_after(value):
    """Parse Retry-After header string into int or float seconds."""
    num = float(value)
    return int(num) if num.is_integer() else num


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch all ticket pages from `api`, handling 429/Timeout retries and 400/401 errors.

    Returns (unique_rows, stats) keeping the first occurrence of each ticket_id.
    """
    if headers is None:
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        req_headers = {"Authorization": f"Bearer {token}"}
    else:
        req_headers = dict(headers)

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    all_rows = []
    page = 1

    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=req_headers)
            except requests.exceptions.Timeout as exc:
                consecutive_failures += 1
                stats["timeouts"] += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Exceeded 5 consecutive failures on page {page}: timeout"
                    ) from exc
                wait_s = 2 ** (consecutive_failures - 1)
                sleep(wait_s)
                stats["simulated_wait_seconds"] += wait_s
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(
                    f"API request failed with HTTP {resp.status_code} on page {page}"
                )

            if resp.status_code == 429:
                consecutive_failures += 1
                stats["rate_limited_429"] += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Exceeded 5 consecutive failures on page {page}: HTTP 429"
                    )
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    wait_s = _parse_retry_after(retry_after)
                else:
                    wait_s = 2 ** (consecutive_failures - 1)
                sleep(wait_s)
                stats["simulated_wait_seconds"] += wait_s
                continue

            if not resp.ok:
                raise RuntimeError(
                    f"Unexpected API response HTTP {resp.status_code} on page {page}"
                )

            batch = resp.json()
            break

        if not batch:
            break

        stats["pages_with_data"] += 1
        stats["raw_rows_fetched"] += len(batch)
        all_rows.extend(batch)
        page += 1

    seen_ids = set()
    unique_rows = []
    for row in all_rows:
        tid = row["ticket_id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(all_rows) - len(unique_rows)
    return unique_rows, stats


def main():
    """Run ticket ingestion against MockTicketAPI and write outputs/ingest_report.json."""
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    auth_api = MockTicketAPI()
    auth_status = None
    try:
        fetch_all(auth_api, per_page=50, sleep=lambda s: None, headers={})
    except RuntimeError as exc:
        match = re.search(r"\b(\d{3})\b", str(exc))
        if match:
            auth_status = int(match.group(1))

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_api.calls > 1

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Wrote outputs/ingest_report.json:", stats)


if __name__ == "__main__":
    main()
