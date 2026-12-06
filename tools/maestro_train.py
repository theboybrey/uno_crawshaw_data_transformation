#!/usr/bin/env python3
"""
First controlled training run in uno_maestro (1184383): Run H configuration, explicit validation set.

  python tools/maestro_train.py configure   # create the image-classification impulse (Run H blocks), set DSP to RGB
  python tools/maestro_train.py features    # generate features, then check the included samples = train + validation
  python tools/maestro_train.py train [run] [script]   # ONE training job (expert mode if a script is given);
                                                      # watch steps/epoch, stop on a validation mismatch
  python tools/maestro_train.py results [run]          # metrics, confusion (must sum to N_VAL), per-class, RAM/flash

Endpoints are the ones in Edge Impulse's API (SDK edgeimpulse_api 1.98.9): POST /impulse (createImpulse),
POST /dsp/{dspId} (setDspConfig), POST /jobs/generate-features, GET /dsp/{dspId}/metadata,
POST /jobs/train/keras/{learnId} (trainKerasJob), GET /jobs/{id}/status, GET /jobs/{id}/stdout,
POST /jobs/{id}/cancel, GET /training/keras/{learnId}/metadata. Key handling: tools/maestro_upload.py.
The test samples (testing category, disabled) are never enabled or classified here.
"""
import base64
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import maestro_upload as M  # noqa: E402
import maestro_apply_split as A  # noqa: E402

RUN = sys.argv[2] if len(sys.argv) > 2 else "run1"
SCRIPT = Path(sys.argv[3]) if len(sys.argv) > 3 else None
OUT = ROOT / "reports" / f"maestro_{RUN}.json"
LOG = ROOT / "reports" / f"maestro_{RUN}_train.log"
TARGET_MCU = "arduino-nano-33-ble"
# runs 1-5: 2159 / 319; from run 6: + 264 no_card samples (229 training, 35 validation, tools/maestro_nocard.py)
N_TRAIN, N_VAL, N_TEST = 2388, 354, 335

# Run H (run 22): 128x128 fit-long RGB, MobileNetV1 0.25 transfer learning, 256 neurons, dropout 0.3,
# 100 cycles, lr 0.001, augmentation "all", auto class weights, int8. Validation: the explicit validation set.
IMPULSE = {
    "name": "Run H baseline (128x128 RGB, MobileNetV1 0.25)",
    "inputBlocks": [{"id": 1, "type": "image", "name": "Image", "title": "Image data", "imageWidth": 128,
                     "imageHeight": 128, "resizeMode": "fit-long", "resizeMethod": "lanczos3",
                     "cropAnchor": "middle-center"}],
    "dspBlocks": [{"id": 2, "type": "image", "name": "Image", "axes": ["image"], "title": "Image", "input": 1,
                   "implementationVersion": 1, "namedAxes": [{"name": "Image", "required": True,
                                                              "selectedAxis": "image"}]}],
    "learnBlocks": [{"id": 3, "type": "keras-transfer-image", "name": "Transfer learning", "dsp": [2],
                     "title": "Transfer Learning (Images)"}],
}
DSP_CONFIG = {"channels": "RGB"}
TRAIN = {"mode": "visual",
         "visualLayers": [{"type": "transfer_mobilenetv1_a25_d100", "neurons": 256, "dropoutRate": 0.3}],
         "trainingCycles": 100, "learningRate": 0.001, "batchSize": 32, "autoClassWeights": True,
         "augmentationPolicyImage": "all", "profileInt8": True, "selectedModelType": "int8",
         "trainTestSplit": 0.2}
STEPS = math.ceil(N_TRAIN / TRAIN["batchSize"])          # 68 if exactly the training category is trained on


def ids():
    imp = M.api("GET", "/impulse").get("impulse")
    if not imp:
        sys.exit("no impulse; run configure first")
    return imp, imp["dspBlocks"][0]["id"], imp["learnBlocks"][0]["id"]


def wait(job, label, poll=20, timeout=3900, watch=None):
    t0 = time.time()
    while True:
        st = M.api("GET", f"/jobs/{job}/status")["job"]
        if watch:
            watch()
        if st.get("finished"):
            print(f"{label} job {job} finished ok={st.get('finishedSuccessful')} after {time.time() - t0:.0f}s",
                  flush=True)
            return st
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{label} job {job} still running")
        time.sleep(poll)


def stdout(job, limit=1000):
    r = M.api("GET", f"/jobs/{job}/stdout", limit=limit)
    return "\n".join(x.get("data", "").rstrip() for x in reversed(r.get("stdout", [])))


def live_check():
    M.verify_project()
    live = A.live_all()
    c = {k: 0 for k in ("training/enabled", "validation/enabled", "testing/disabled")}
    other = 0
    for s in live.values():
        k = f"{s['category']}/{'disabled' if s['isDisabled'] else 'enabled'}"
        if k in c:
            c[k] += 1
        else:
            other += 1
    if (c["training/enabled"], c["validation/enabled"], c["testing/disabled"], other) != (N_TRAIN, N_VAL, N_TEST, 0):
        sys.exit(f"refusing: live dataset is not {N_TRAIN}/{N_VAL}/{N_TEST} (train/val/test disabled): {c}, other {other}")
    if M.api("GET", "").get("explicitValidationEnabled") is not True:
        sys.exit("refusing: explicitValidationEnabled is not true")
    return live


def cmd_configure():
    live_check()
    if M.api("GET", "/impulse").get("impulse"):
        sys.exit("refusing: an impulse already exists; not overwriting it")
    r = M.api("POST", "/impulse", IMPULSE)
    imp, dsp, learn = ids()
    print("impulse created:", json.dumps({"input": imp["inputBlocks"][0], "dsp": imp["dspBlocks"][0]["type"],
                                          "learn": imp["learnBlocks"][0]["type"], "dspId": dsp, "learnId": learn,
                                          "response": {k: v for k, v in r.items() if k != "success"}}))
    M.api("POST", f"/dsp/{dsp}", {"config": DSP_CONFIG})
    cfg = M.api("GET", f"/dsp/{dsp}")
    ch = [i["value"] for g in cfg.get("config", []) for i in g["items"] if i.get("param") == "channels"]
    if ch != ["RGB"]:
        sys.exit(f"DSP colour depth is {ch}, expected RGB")
    print("DSP colour depth: RGB")


def cmd_features():
    live = live_check()
    imp, dsp, learn = ids()
    r = M.api("POST", "/jobs/generate-features", {"dspId": dsp, "skipFeatureExplorer": True})
    st = wait(r["id"], "features")
    if not st.get("finishedSuccessful"):
        print(stdout(r["id"])[-3000:])
        sys.exit("feature generation failed")
    md = M.api("GET", f"/dsp/{dsp}/metadata")
    inc = {s["id"] for s in md["includedSamples"]}
    want = {i for i, s in live.items() if s["category"] in ("training", "validation") and not s["isDisabled"]}
    test = {i for i, s in live.items() if s["category"] == "testing"}
    print(f"features: {md.get('featureCount')} per sample; included samples {len(inc)}; labels {len(md['labels'])}: "
          f"{md['labels']}")
    print(f"included == train+validation ({len(want)}): {inc == want}; test samples included: {len(inc & test)}")
    if inc & test:
        sys.exit("refusing: test samples were included in feature generation")
    if inc != want:
        print("note: included set differs from train+validation:", len(inc - want), "extra,", len(want - inc), "missing")


def cmd_train():
    live_check()
    imp, dsp, learn = ids()
    jobs = M.api("GET", "/jobs").get("jobs", [])
    if any(not j.get("finished") for j in jobs):
        sys.exit("refusing: a job is already running")
    body = TRAIN
    if SCRIPT:
        # expert mode: store the script first, send only expert fields (visual fields make Edge Impulse
        # regenerate the default script); EPOCHS is fixed inside the script.
        script = SCRIPT.read_text()
        M.api("POST", f"/training/keras/{learn}", {"mode": "expert", "script": script})
        body = {"mode": "expert", "script": script, "autoClassWeights": True, "profileInt8": True,
                "selectedModelType": "int8", "trainTestSplit": 0.2}
    r = M.api("POST", f"/jobs/train/keras/{learn}", body)
    job = r["id"]
    if SCRIPT:
        stored = M.api("GET", f"/training/keras/{learn}")
        if stored.get("mode") != "expert" or stored.get("script") != body["script"]:
            M.api("POST", f"/jobs/{job}/cancel")
            sys.exit("expert script was not kept by Edge Impulse; training job cancelled")
        print("expert script stored and unchanged after launch", flush=True)
    print(f"training job {job} started; expecting {STEPS} steps per epoch (batch {TRAIN['batchSize']}, "
          f"{N_TRAIN} training samples)", flush=True)
    state = {"checked": False, "steps": None}

    def watch():
        if state["checked"]:
            return
        log = stdout(job)
        v = re.search(r"Training on (\d+) inputs, validating on (\d+) inputs", log)
        if v and (int(v.group(1)), int(v.group(2))) != (N_TRAIN, N_VAL):
            state["checked"] = True
            M.api("POST", f"/jobs/{job}/cancel")
            print(f"training cancelled: log says {v.group(0)}", flush=True)
            return
        m = re.search(r"^(\d+)/(\d+) - ", log, re.M)      # first epoch summary line, e.g. "68/68 - 7s - loss"
        if m:
            state["steps"] = int(m.group(2))
            state["checked"] = True
            ok = state["steps"] == STEPS
            print(f"epoch 1: {state['steps']} steps per epoch -> {'OK' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                M.api("POST", f"/jobs/{job}/cancel")
                print("training cancelled: the step count does not match the explicit training/validation split", flush=True)

    st = wait(job, "train", poll=30, watch=watch)
    LOG.write_text(stdout(job, limit=5000))
    v = re.search(r"Training on (\d+) inputs, validating on (\d+) inputs", LOG.read_text())
    state["log_counts"] = v.group(0) if v else None
    rec = {"job": job, "status": {k: st.get(k) for k in ("finished", "finishedSuccessful", "created", "started")},
           "steps_per_epoch": state["steps"], "expected_steps": STEPS, "log_counts": state.get("log_counts"),
           "train_body": {k: v for k, v in body.items() if k != "script"}, "script": str(SCRIPT) if SCRIPT else None, "impulse": imp,
           "dsp_config": DSP_CONFIG}
    OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("job", "status", "steps_per_epoch", "expected_steps")}))


def raw_get(path):
    import urllib.request
    req = urllib.request.Request(f"{M.STUDIO}/{M.PROJECT_ID}{path}", headers={"x-api-key": M.key()})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def profile_int8(learn):
    """Studio sometimes skips the on-device estimate; profile the int8 model for the Nano (as tools/ei_train.py)."""
    model = raw_get(f"/learn-data/{learn}/model/tflite-int8")
    r = M.api("POST", "/jobs/profile-tflite", {"tfliteFileBase64": base64.b64encode(model).decode(),
                                               "device": TARGET_MCU})
    wait(r["id"], "profile")
    res = M.api("GET", f"/jobs/profile-tflite/{r['id']}/result")
    return {"ram": res["memory"]["eon"]["ram"], "flash": res["memory"]["eon"]["rom"],
            "latency_ms": res.get("timePerInferenceMs"), "profiled_separately": True}


def cmd_results():
    rec = json.loads(OUT.read_text())
    imp, dsp, learn = ids()
    m = M.api("GET", f"/training/keras/{learn}/metadata")
    rec["classNames"] = m.get("classNames")
    for mm in m.get("modelValidationMetrics") or []:
        v = mm["type"]
        cm = mm.get("confusionMatrix") or []
        rec[v] = {"val_accuracy": mm.get("accuracy"), "val_loss": mm.get("loss"), "confusion": cm,
                  "confusion_total": int(round(sum(sum(r) for r in cm))), "report": mm.get("report")}
        for p in mm.get("onDevicePerformance") or []:
            if p.get("mcu") == TARGET_MCU:
                rec[v].update({"ram": p["eon"]["ramRequired"], "flash": p["eon"]["romRequired"],
                               "latency_ms": p.get("latency"), "has_performance": p.get("hasPerformance")})
    if "int8" in rec and not rec["int8"].get("has_performance"):
        rec["int8"].update(profile_int8(learn))
    log = LOG.read_text() if LOG.exists() else ""
    ep = re.findall(r"loss: ([\d.]+) - accuracy: ([\d.]+) - val_loss: ([\d.]+) - val_accuracy: ([\d.]+)", log)
    if ep:
        rec["last_epoch"] = dict(zip(("loss", "accuracy", "val_loss", "val_accuracy"), map(float, ep[-1])))
        rec["epochs_logged"] = len(ep)
    rec["validation_total_ok"] = all(rec.get(v, {}).get("confusion_total") == N_VAL for v in ("float32", "int8")
                                     if v in rec)
    OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("impulse",)}, indent=1)[:6000])


if __name__ == "__main__":
    {"configure": cmd_configure, "features": cmd_features, "train": cmd_train, "results": cmd_results}[sys.argv[1]]()
