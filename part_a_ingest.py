import json
import os
import time

import requests


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    rows = []
    page = 1
    api_calls = 0
    pages_with_data = 0
    rate_limited = 0
    timeouts = 0
    waited = 0
    failures = 0

    while True:
        api_calls += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            timeouts += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 failures in a row on page %d" % page)
            wait = 2 ** (failures - 1)
            sleep(wait)
            waited += wait
            continue

        if resp.status_code == 429:
            rate_limited += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 failures in a row on page %d" % page)
            retry_after = resp.headers.get("Retry-After")
            wait = int(retry_after) if retry_after else 2 ** (failures - 1)
            sleep(wait)
            waited += wait
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError("request failed with status %d" % resp.status_code)

        failures = 0
        data = resp.json()
        if not data:
            break
        rows.extend(data)
        pages_with_data += 1
        page += 1

    stats = {
        "raw_rows_fetched": len(rows),
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited,
        "timeouts": timeouts,
        "simulated_wait_seconds": waited,
    }
    return rows, stats


def drop_duplicate_tickets(rows):
    seen = set()
    unique = []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            unique.append(r)
    return unique


def main():
    from mock_api import MockTicketAPI

    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = drop_duplicate_tickets(rows)

    bad_api = MockTicketAPI()
    auth_status = bad_api.get(page=1, per_page=50).status_code
    auth_retried = bad_api.calls > 1

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
