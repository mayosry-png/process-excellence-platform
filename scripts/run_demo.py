"""Run the whole platform on the bundled sample: generate, ingest, analyse, report.

    python scripts/run_demo.py

Produces data/process.db, reports/findings.md and reports/findings.html, and
prints the headline numbers. Safe to re-run: it regenerates the sample only when
the file is missing, and the database skips duplicate events.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import db  # noqa: E402
from app.config import Settings  # noqa: E402
from app.pipeline import ingest_file, run_pipeline, summary_text  # noqa: E402

SAMPLE = ROOT / "data" / "sample_event_log.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=str(SAMPLE))
    parser.add_argument("--db", default=os.environ.get("PEP_DB_PATH", str(ROOT / "data" / "process.db")))
    parser.add_argument("--out", default=str(ROOT / "reports"))
    parser.add_argument("--cases", type=int, default=10, help="cases per day for the generated sample")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sla", type=float, default=24.0, help="SLA target in hours")
    parser.add_argument("--stage-sla", default="Legal Review=8,Compliance Check=4",
                        help="per-stage targets, e.g. 'Legal Review=8,Compliance Check=4'")
    parser.add_argument("--regenerate", action="store_true", help="rebuild the sample log even if it exists")
    args = parser.parse_args()

    os.environ["PEP_SLA_HOURS"] = str(args.sla)
    os.environ["PEP_STAGE_SLA"] = args.stage_sla
    settings = Settings.from_env().with_db(args.db)

    log_path = Path(args.log)
    synthetic = False
    if args.regenerate or not log_path.exists():
        from scripts.generate_sample_data import generate, write_csv

        print(f"generating sample log ({args.cases}/day over {args.days} days, seed {args.seed}) ...")
        rows = generate(args.cases, args.days, args.seed, datetime(2026, 9, 1))
        write_csv(rows, log_path)
        synthetic = True
    else:
        synthetic = log_path.resolve() == SAMPLE.resolve()

    conn = db.connect(settings.db_path)
    print(f"ingesting {log_path} -> {settings.db_path}")
    ingest = ingest_file(conn, log_path, settings)
    meta = ingest.as_dict()
    meta["events"] = ingest.rows_loaded
    meta["synthetic"] = synthetic
    events = db.fetch_events(conn)
    meta["period"] = f"{events['ts'].min():%Y-%m-%d} to {events['ts'].max():%Y-%m-%d}"

    result = run_pipeline(conn, settings, ingest_meta=meta, output_dir=args.out)
    print()
    print(summary_text(result.bundle))
    print()
    print(f"report: {result.html_path}")
    print(f"markdown: {result.markdown_path}")
    print(f"database: {settings.db_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
