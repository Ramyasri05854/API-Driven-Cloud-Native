from datetime import datetime, timezone
from pathlib import Path
import json
import os
import platform
from fastapi import FastAPI, HTTPException

app = FastAPI(
    title="AIMLCZG549 Cloud ML Pipeline API",
    version="1.0.0",
    description="Exposes application, flow, and deployment details retrieved via built-in/runtime APIs.",
)

LOG_FILE = Path("data/logs/pipeline_runs.jsonl")


def _load_runs() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    return [
        json.loads(line)
        for line in LOG_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@app.get("/health", status_code=200)
def health_check() -> dict:
    return {"status": "ok", "timestamp_utc": datetime.now(timezone.utc).isoformat()}


@app.get("/app-details", status_code=200)
def get_application_details() -> dict:
    runs = _load_runs()
    latest_run = runs[-1] if runs else None

    registered_flows = [
        {"path": route.path, "methods": sorted(list(route.methods or []))}
        for route in app.routes
        if hasattr(route, "path")
    ]

    details = {
        "1_service_and_version": {
            "title": app.title,
            "version": app.version,
            "openapi_version": app.openapi_version,
        },
        "2_deployment_environment": {
            "environment": os.getenv("APP_ENV", "cloud-vm"),
            "deployment_id": os.getenv("DEPLOYMENT_ID", "vm-docker-compose-01"),
            "hostname": platform.node(),
            "python_version": platform.python_version(),
        },
        "3_workflow_and_schedule": {
            "schedule_interval_seconds": 120,
            "steps": ["1.3_preprocessing", "1.4_eda", "1.5_logging"],
            "total_recorded_runs": len(runs),
            "latest_run": latest_run,
        },
        "4_registered_api_routes": registered_flows,
        "5_runtime_platform": {
            "os": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
    }
    return {"details_count": len(details), "application_details": details}


@app.get("/pipeline/runs/{run_id}", status_code=200)
def get_run_by_id(run_id: str) -> dict:
    for r in _load_runs():
        if r.get("run_id") == run_id:
            return r
    raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")