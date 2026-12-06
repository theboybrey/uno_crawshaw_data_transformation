#!/usr/bin/env python3
"""
Export the live uno_maestro (1184383) model as an Arduino library (int8, EON compiler).

  python tools/maestro_deploy.py build     # build job + download to firmware/lib/uno_maestro_inferencing.zip

Refuses unless the live model is run 5 (the model that was tested). Endpoints (SDK edgeimpulse_api 1.98.9):
POST /jobs/build-ondevice-model?type=arduino {"engine": "tflite-eon", "modelType": "int8"},
GET /deployment/download?type=arduino&modelType=int8&engine=tflite-eon.
"""
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import maestro_upload as M  # noqa: E402
import maestro_train as T  # noqa: E402

RUN5_CREATED = "2026-12-06T05:53:02.372Z"
ZIP = ROOT / "firmware" / "lib" / "uno_maestro_inferencing.zip"
REC = ROOT / "reports" / "maestro_deploy_run5.json"


def cmd_build():
    M.verify_project()
    md = M.api("GET", "/training/keras/3/metadata")
    if md.get("created") != RUN5_CREATED:
        sys.exit(f"refusing: live model is not run 5 (created {md.get('created')})")
    r = M.api("POST", "/jobs/build-ondevice-model", {"engine": "tflite-eon", "modelType": "int8"}, type="arduino")
    st = T.wait(r["id"], "build", poll=10, timeout=1800)
    if not st.get("finishedSuccessful"):
        print(T.stdout(r["id"])[-3000:])
        sys.exit("build failed")
    q = urllib.parse.urlencode({"type": "arduino", "modelType": "int8", "engine": "tflite-eon"})
    data = T.raw_get(f"/deployment/download?{q}")
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    ZIP.write_bytes(data)
    rec = {"run": "run5", "model_created": md["created"], "classes": md["classNames"], "build_job": r["id"],
           "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "type": "arduino",
           "engine": "tflite-eon", "modelType": "int8", "zip": str(ZIP.relative_to(ROOT)),
           "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    REC.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    {"build": cmd_build}[sys.argv[1]]()
