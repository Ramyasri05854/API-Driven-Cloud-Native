from datetime import datetime, timezone
from pathlib import Path
import json
import time
import traceback

from src.eda import run_eda
from src.ingest_preprocess import run_preprocessing

LOG_FILE = Path("data/logs/pipeline_runs.jsonl")


def execute_once() -> dict:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    try:
        prep = run_preprocessing()
        eda = run_eda()
        duration_sec = round(time.perf_counter() - t0, 3)

        record = {
            "run_id": f"run-{int(time.time())}",
            "timestamp_utc": started_at,
            "status": "SUCCESS",
            "duration_sec": duration_sec,
            "rows_processed": prep["rows"],
            "missing_imputed": prep["total_missing_before"] - prep["total_missing_after"],
            "top_feature": next(iter(eda["top_feature_importances"].keys()), "N/A"),
            "error": None,
        }
    except Exception as exc:
        duration_sec = round(time.perf_counter() - t0, 3)
        record = {
            "run_id": f"run-{int(time.time())}",
            "timestamp_utc": started_at,
            "status": "FAILED",
            "duration_sec": duration_sec,
            "rows_processed": 0,
            "missing_imputed": 0,
            "top_feature": "N/A",
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def run_scheduler_loop(interval_seconds: int = 120) -> None:
    execute_once()
    while True:
        time.sleep(interval_seconds)
        execute_once()


if __name__ == "__main__":
    run_scheduler_loop(interval_seconds=120)