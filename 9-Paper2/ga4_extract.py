"""
ga4_extract.py
==============

C2 step S2: runs the GA4 extraction query of the deposited rules ONCE and saves the rows.

    python 9-Paper2/ga4_extract.py --project <sandbox project id>

- The SQL is read from docs/paper2/c2_ga4_rules_2026-12-19.md (Zenodo 10.5281/zenodo.25417837);
  the script stops if the file's SHA-256 is not the deposited one.
- Run once: the BigQuery job id is written to 1-Data/ga4/s2_job.json as soon as the job is created.
  A later call fetches the result of that same job (BigQuery keeps it for about 24 hours) and never
  starts a new query. If the raw file exists, the script stops.
- Credentials: the gcloud login of this computer (gcloud auth print-access-token).
- Output (git-ignored): 1-Data/ga4/raw/ga4_events_raw.parquet.
  Committed: 5-Results/paper2__ga4-s2-event-counts.csv (rows per event name) and the stop rule.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from google.cloud import bigquery
from google.oauth2.credentials import Credentials

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "docs/paper2/c2_ga4_rules_2026-12-19.md"
RULES_SHA256 = "a775193e3032ac65c894e196547c6685ee1d0a79d1466a293140586541d05f5c"
OUT = ROOT / "1-Data/ga4"
RAW = OUT / "raw/ga4_events_raw.parquet"
JOB = OUT / "s2_job.json"
COUNTS = ROOT / "5-Results/paper2__ga4-s2-event-counts.csv"
EVENTS = ["view_item", "add_to_cart", "remove_from_cart", "begin_checkout",
          "add_shipping_info", "add_payment_info", "purchase"]
REQUIRED = ["add_to_cart", "purchase", "begin_checkout", "add_payment_info"]  # rules §6, S2

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
args = ap.parse_args()

if RAW.exists():
    sys.exit(f"{RAW} exists: S2 has already been run.")

text = RULES.read_bytes()
if hashlib.sha256(text).hexdigest() != RULES_SHA256:
    sys.exit("The rules file differs from the deposited version.")
sql = re.search(r"```sql\n(.*?)```", text.decode("utf-8"), re.S).group(1)

gcloud = "gcloud.cmd" if sys.platform == "win32" else "gcloud"
token = subprocess.run([gcloud, "auth", "print-access-token"], capture_output=True, text=True,
                       check=True).stdout.strip()
client = bigquery.Client(project=args.project, credentials=Credentials(token))

OUT.mkdir(parents=True, exist_ok=True)
if JOB.exists():
    info = json.loads(JOB.read_text())
    job = client.get_job(info["job_id"], location=info["location"])
    print(f"fetching the result of job {job.job_id} (not a new query)")
else:
    job = client.query(sql, job_config=bigquery.QueryJobConfig(use_query_cache=False))
    JOB.write_text(json.dumps({"job_id": job.job_id, "location": job.location,
                               "created_utc": datetime.now(timezone.utc).isoformat()}, indent=1))
    print(f"job {job.job_id} started")

table = job.result().to_arrow(create_bqstorage_client=True)
RAW.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(table, RAW)

info = json.loads(JOB.read_text())
info.update({"rows": table.num_rows, "bytes_processed": job.total_bytes_processed,
             "bytes_billed": job.total_bytes_billed, "started_utc": job.started.isoformat(),
             "ended_utc": job.ended.isoformat()})
JOB.write_text(json.dumps(info, indent=1))

names = pd.Series(table.column("event_name").to_pylist())
counts = names.value_counts().reindex(EVENTS, fill_value=0)
counts = counts.rename_axis("event_name").reset_index(name="rows")
counts.loc[len(counts)] = ["total", int(counts["rows"].sum())]
counts.to_csv(COUNTS, index=False, lineterminator="\n")

missing = [e for e in REQUIRED if int(counts.set_index("event_name").loc[e, "rows"]) == 0]
print(counts.to_string(index=False))
print(f"rows {table.num_rows:,}; bytes processed {job.total_bytes_processed:,}; "
      f"billed {job.total_bytes_billed:,}")
print("STOP RULE: C2 is dropped, missing " + ", ".join(missing) if missing
      else "stop rule: all four required events present, C2 continues")
