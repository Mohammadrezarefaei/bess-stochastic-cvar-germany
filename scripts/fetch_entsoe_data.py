#!/usr/bin/env python3
"""Fetch the real ENTSO-E dataset into ``data/real/monthly/``.

Needs a free ENTSO-E Transparency Platform API token in the environment:

    export ENTSO_E_TOKEN=...   # your own token, never commit it
    python scripts/fetch_entsoe_data.py --year 2025

Register at https://transparency.entsoe.eu, request REST API access, then
generate a security token under My Account. Series fetched, monthly chunks,
quarter-hourly as published: day-ahead prices (A44, DE-LU bidding zone
10Y1001A1001A82H), actual solar generation (A75/A16/B16), day-ahead solar
forecast (A69/A01/B16) and imbalance prices (A85, Germany control area
10Y1001A1001A83F). Existing monthly files are skipped, so reruns resume.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://web-api.tp.entsoe.eu/api"
DE_LU = "10Y1001A1001A82H"
DE_CTA = "10Y1001A1001A83F"

SERIES = {
    "day-ahead": ({"documentType": "A44", "in_Domain": DE_LU,
                   "out_Domain": DE_LU}, "price.amount", "price"),
    "solar-actual": ({"documentType": "A75", "processType": "A16",
                      "psrType": "B16", "in_Domain": DE_LU},
                     "quantity", "quantity_mw"),
    "solar-forecast": ({"documentType": "A69", "processType": "A01",
                        "psrType": "B16", "in_Domain": DE_LU},
                       "quantity", "quantity_mw"),
    "imbalance": ({"documentType": "A85", "controlArea_Domain": DE_CTA},
                  "imbalance_Price.amount", "price"),
}


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def parse_points(xml_text, value_field):
    docs = [d for d in xml_text.split("<?xml") if d.strip()]
    if len(docs) > 1:
        rows = []
        for doc in docs:
            rows.extend(parse_points("<?xml" + doc, value_field))
        return sorted(rows)
    root = ET.fromstring(xml_text)
    rows = []
    for series in root.iter():
        if _local(series.tag) != "TimeSeries":
            continue
        for period in series:
            if _local(period.tag) != "Period":
                continue
            start = resolution = None
            for child in period:
                if _local(child.tag) == "timeInterval":
                    for sub in child:
                        if _local(sub.tag) == "start":
                            start = sub.text
                elif _local(child.tag) == "resolution":
                    resolution = child.text
            if not start:
                continue
            start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
            step = timedelta(minutes=15) if resolution == "PT15M" \
                else timedelta(hours=1)
            for point in period:
                if _local(point.tag) != "Point":
                    continue
                position = value = None
                for sub in point:
                    if _local(sub.tag) == "position":
                        position = int(sub.text)
                    elif _local(sub.tag) == value_field:
                        value = float(sub.text)
                if position is not None and value is not None:
                    ts = start_dt + step * (position - 1)
                    rows.append((ts.astimezone(timezone.utc).isoformat(),
                                 value, resolution))
    # Prefer quarter-hourly over hourly prices at shared timestamps.
    seen, out = set(), []
    for row in sorted(rows, key=lambda r: (r[0], r[2] != "PT15M")):
        if row[0] not in seen:
            seen.add(row[0])
            out.append(row)
    return out


def fetch(params, token):
    query = dict(params, securityToken=token)
    url = BASE + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, headers={"Accept": "application/xml"})
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read()
    if raw[:2] == b"PK":  # ENTSO-E sometimes returns a zip of XML
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            return "\n".join(
                archive.read(name).decode("utf-8", "replace")
                for name in archive.namelist() if name.endswith(".xml"))
    return raw.decode("utf-8", "replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--out-dir", default="data/real/monthly")
    args = parser.parse_args()
    token = os.environ.get("ENTSO_E_TOKEN")
    if not token:
        sys.exit("Set ENTSO_E_TOKEN to your ENTSO-E API token first.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (params, value_field, value_name) in SERIES.items():
        for month in range(1, 13):
            start = f"{args.year}{month:02d}010000"
            end = f"{args.year + (month == 12)}{month % 12 + 1:02d}010000"
            out = out_dir / f"{name}_{args.year}-{month:02d}.csv"
            if out.exists() and out.stat().st_size > 200:
                print("skip", out.name)
                continue
            for attempt in range(1, 5):
                try:
                    xml = fetch(dict(params, periodStart=start,
                                     periodEnd=end), token)
                    if "Acknowledgement_MarketDocument" in xml:
                        raise RuntimeError("no data returned")
                    rows = parse_points(xml, value_field)
                    if not rows:
                        raise RuntimeError("zero points parsed")
                    with open(out, "w", newline="") as handle:
                        writer = csv.writer(handle)
                        writer.writerow(["timestamp_utc", value_name,
                                         "currency", "resolution", "psr_type"])
                        for ts, value, resolution in rows:
                            writer.writerow([ts, value, "", resolution, ""])
                    print("ok", out.name, len(rows), "points")
                    break
                except Exception as exc:  # noqa: BLE001 - retry any fetch error
                    print("retry", out.name, attempt, exc)
                    time.sleep(10 * attempt)
            else:
                sys.exit(f"failed to fetch {out.name}")
            time.sleep(2)


if __name__ == "__main__":
    main()
