"""Build a synthetic enterprise attack history from CISA KEV and FIRST EPSS.

The timeline is simulated; it is not a record of attacks against any real
organization. The KEV catalog does not provide CVSS scores, so the output
omits CVSS rather than inventing values.

Install: pip install requests pandas
Run:     python generate_org_attack_history.py
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests


KEV_URL = (
    "https://www.cisa.gov/sites/default/files/feeds/"
    "known_exploited_vulnerabilities.json"
)
EPSS_URL = "https://api.first.org/data/v1/epss"
OUTPUT = Path(__file__).with_name("org_attack_history.csv")
RANDOM_SEED = 42
HISTORY_DAYS = 730
TARGET_EVENTS = 4_000
ONE_OFF_EVENTS = 1_600
RECURRING_EVENTS = TARGET_EVENTS - ONE_OFF_EVENTS
RECURRING_CVE_POOL_SIZE = 120
REQUEST_TIMEOUT = 45


def fetch_kev(session: requests.Session) -> pd.DataFrame:
    response = session.get(KEV_URL, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    vulnerabilities = payload.get("vulnerabilities", [])
    if not vulnerabilities:
        raise ValueError("CISA KEV response did not contain vulnerabilities.")
    kev = pd.DataFrame(vulnerabilities)
    kev["cveID"] = kev["cveID"].astype(str).str.upper()
    return kev.drop_duplicates("cveID")


def fetch_epss(session: requests.Session, cve_ids: list[str]) -> pd.DataFrame:
    """Query FIRST in batches under its documented 2,000-character CVE limit."""
    rows: list[dict] = []
    batch: list[str] = []
    for cve_id in cve_ids:
        candidate = batch + [cve_id]
        if batch and len(",".join(candidate)) > 1900:
            rows.extend(_fetch_epss_batch(session, batch))
            batch = [cve_id]
        else:
            batch = candidate
    if batch:
        rows.extend(_fetch_epss_batch(session, batch))

    if not rows:
        return pd.DataFrame(columns=["cveID", "epss", "epss_percentile"])
    epss = pd.DataFrame(rows).rename(
        columns={"cve": "cveID", "percentile": "epss_percentile"}
    )
    epss["cveID"] = epss["cveID"].astype(str).str.upper()
    epss["epss"] = pd.to_numeric(epss["epss"], errors="coerce")
    epss["epss_percentile"] = pd.to_numeric(
        epss["epss_percentile"], errors="coerce"
    )
    return epss[["cveID", "epss", "epss_percentile"]].drop_duplicates("cveID")


def _fetch_epss_batch(
    session: requests.Session, cve_ids: list[str]
) -> list[dict]:
    response = session.get(
        EPSS_URL,
        params={"cve": ",".join(cve_ids)},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json().get("data", [])


def cwe_category(value: object) -> str:
    """Normalize CISA's CWE list into a compact category string."""
    if not isinstance(value, list) or not value:
        return "Unknown"
    names = sorted(
        {
            str(item.get("name", "")).strip()
            for item in value
            if isinstance(item, dict) and item.get("name")
        }
    )
    return ";".join(names) if names else "Unknown"


def simulate_timeline(kev_epss: pd.DataFrame) -> pd.DataFrame:
    """Create recurring CVE bursts plus distinct one-off CVE attacks."""
    rng = random.Random(RANDOM_SEED)
    end = date.today()
    start = end - timedelta(days=HISTORY_DAYS - 1)

    # Make a pool weighted toward vulnerabilities with higher current EPSS.
    # A small floor ensures less-scored KEVs can still appear in the simulation.
    pool = kev_epss.copy()
    pool["epss"] = pd.to_numeric(pool["epss"], errors="coerce").fillna(0.0)
    weights = [0.05 + min(max(float(score), 0.0), 1.0) * 4 for score in pool["epss"]]
    cv_records = pool.to_dict("records")

    if len(cv_records) <= ONE_OFF_EVENTS:
        raise ValueError(
            f"Need more than {ONE_OFF_EVENTS} KEV CVEs to reserve distinct one-off attacks; "
            f"only received {len(cv_records)}."
        )
    recurring_pool_size = min(RECURRING_CVE_POOL_SIZE, len(cv_records) - ONE_OFF_EVENTS)
    recurring_indices = rng.choices(range(len(cv_records)), weights=weights, k=recurring_pool_size)
    recurring_pool = [cv_records[index] for index in sorted(set(recurring_indices))]
    # In the unlikely case weighted draws produced duplicates, top up without replacement.
    used = {item["cveID"] for item in recurring_pool}
    remaining_records = [item for item in cv_records if item["cveID"] not in used]
    if len(recurring_pool) < recurring_pool_size:
        add_count = recurring_pool_size - len(recurring_pool)
        recurring_pool.extend(rng.sample(remaining_records, add_count))
        used = {item["cveID"] for item in recurring_pool}
        remaining_records = [item for item in cv_records if item["cveID"] not in used]

    raw_events: list[dict] = []
    # Schedule recurring attacks around 40 burst windows across the two-year period.
    burst_centers = [start + timedelta(days=rng.randint(0, HISTORY_DAYS - 1)) for _ in range(40)]
    for _ in range(RECURRING_EVENTS):
        item = rng.choice(recurring_pool)
        center = rng.choice(burst_centers)
        event_day = min(end, max(start, center + timedelta(days=rng.randint(-2, 2))))
        raw_events.append({"event_day": event_day, "item": item})

    # One-off attacks use distinct CVEs outside the recurring pool and occur once.
    one_off_items = rng.sample(remaining_records, ONE_OFF_EVENTS)
    for item in one_off_items:
        event_day = start + timedelta(days=rng.randint(0, HISTORY_DAYS - 1))
        raw_events.append({"event_day": event_day, "item": item})

    raw_events.sort(key=lambda row: (row["event_day"], row["item"]["cveID"]))
    events: list[dict] = []
    last_seen: dict[str, date] = {}
    frequency: dict[str, int] = {}
    for row in raw_events:
        event_day = row["event_day"]
        item = row["item"]
        cve_id = item["cveID"]
        previous = last_seen.get(cve_id)
        events.append(
            {
                "event_date": event_day.isoformat(),
                "cve_id": cve_id,
                "days_since_last_seen": (event_day - previous).days if previous else -1,
                "attack_frequency": frequency.get(cve_id, 0) + 1,
                "cwe_category": item.get("cwe_category", "Unknown"),
                "epss": item.get("epss", pd.NA),
                "epss_percentile": item.get("epss_percentile", pd.NA),
                "simulation": True,
            }
        )
        last_seen[cve_id] = event_day
        frequency[cve_id] = frequency.get(cve_id, 0) + 1

    history = pd.DataFrame(events)
    event_days = pd.to_datetime(history["event_date"])
    labels = []
    for index, cve_id in enumerate(history["cve_id"]):
        later = (history["cve_id"].iloc[index + 1 :] == cve_id)
        later_days = event_days.iloc[index + 1 :]
        within_30_days = ((later_days - event_days.iloc[index]).dt.days <= 30) & later
        labels.append(int(within_30_days.any()))
    history["re_exploited_30d"] = labels
    return history


def main() -> None:
    with requests.Session() as session:
        session.headers.update({"User-Agent": "synthetic-kev-history/1.0"})
        kev = fetch_kev(session)
        epss = fetch_epss(session, kev["cveID"].tolist())

    kev["cwe_category"] = kev.get("cwes", pd.Series(index=kev.index)).map(cwe_category)
    merged = kev.merge(epss, on="cveID", how="left")
    history = simulate_timeline(
        merged[["cveID", "cwe_category", "epss", "epss_percentile"]]
    )
    history.to_csv(OUTPUT, index=False, na_rep="")
    print(f"Saved {len(history):,} simulated events to {OUTPUT}")
    print(f"KEV CVEs: {len(kev):,}; EPSS matches: {merged['epss'].notna().sum():,}")
    print(f"Timeline: {history['event_date'].min()} through {history['event_date'].max()}")


if __name__ == "__main__":
    main()
