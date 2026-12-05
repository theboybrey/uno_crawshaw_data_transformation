#!/usr/bin/env python3
"""Helpers for the uno-symbol training campaign (Edge Impulse Studio API).

Uses ei_dataset.request (key from EDG_API_KEY, never printed; protected projects refused).
"""
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ei_dataset as E  # noqa: E402

DSP_ID, LEARN_ID = 2, 3


def wait_job(job_id, poll=15, timeout=3900, label="job"):
    t0 = time.time()
    while True:
        st = E.request("GET", f"/jobs/{job_id}/status")["job"]
        if st.get("finished"):
            ok = st.get("finishedSuccessful")
            print(f"{label} {job_id} finished ok={ok} after {time.time() - t0:.0f}s", flush=True)
            return st
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{label} {job_id} still running after {timeout}s")
        time.sleep(poll)


def job_log(job_id, limit=200):
    r = E.request("GET", f"/jobs/{job_id}/stdout", {"limit": limit})
    return "\n".join(x.get("data", "").rstrip() for x in reversed(r.get("stdout", [])))


def version(description):
    r = E.request("POST", "/jobs/version", body={"description": description, "makePublic": False,
                                                  "runModelTestingWhileVersioning": False})
    st = wait_job(r["id"], label="version")
    vs = E.request("GET", "/versions").get("versions", [])
    return st, (vs[0] if vs else None)


if __name__ == "__main__":
    if sys.argv[1] == "version":
        st, v = version(sys.argv[2])
        print(json.dumps({k: v.get(k) for k in ("id", "version", "description", "created")} if v else st))


def own_training(data):
    """Own photos in the training category, excluding augmented copies."""
    return [s for s in data["training"] if E.source_of(s) == "own"
            and (s.get("metadata") or {}).get("aug", "none") == "none"]


def plan_dev(data, frac=0.2, seed=7):
    import random
    from collections import defaultdict
    groups = defaultdict(list)
    for s in own_training(data):
        if (s.get("metadata") or {}).get("split") == "dev":
            continue
        groups[s["label"]].append(s["id"])
    rng = random.Random(seed)
    dev = {}
    for label in sorted(groups):
        ids = sorted(groups[label])
        k = int(frac * len(ids) + 0.5)
        if len(ids) >= 2:
            k = max(k, 1)
        dev[label] = sorted(rng.sample(ids, k))
    return dev


def dev_samples(data, split="dev", crop=None):
    """DEV samples of a split; crop=None -> uncropped originals, crop="card" -> card crops."""
    return [s for s in data["training"] if (s.get("metadata") or {}).get("split") == split
            and (s.get("metadata") or {}).get("crop") == crop]


def classify(sample_id, variant="int8"):
    r = E.request("POST", f"/classify/v2/{sample_id}", {"variant": variant})
    if "classifications" not in r and r.get("id"):          # returned a job instead
        wait_job(r["id"], poll=3, label="classify")
        r = E.request("POST", f"/classify/v2/{sample_id}", {"variant": variant})
    res = r["classifications"][0]["result"][0]
    scores = {k: v for k, v in res.items() if isinstance(v, (int, float))}
    return max(scores, key=scores.get), scores


def eval_dev(variant="int8", workers=6, split="dev", crop=None):
    from concurrent.futures import ThreadPoolExecutor
    data = E.all_samples()
    devs = dev_samples(data, split, crop)

    def one(s):
        try:
            return s["id"], s["label"], classify(s["id"], variant)[0]
        except Exception as e:
            return s["id"], s["label"], f"ERROR {str(e)[:80]}"
    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, devs))
    ok = sum(1 for _, t, p in out if t == p)
    return ok / max(len(out), 1), out


TARGET_MCU = "arduino-nano-33-ble"
LOG = Path(__file__).resolve().parent.parent / "reports" / "experiments.jsonl"


def generate_features():
    r = E.request("POST", "/jobs/generate-features", body={"dspId": DSP_ID, "skipFeatureExplorer": True})
    return wait_job(r["id"], poll=20, label="features")


def train(model="transfer_mobilenetv1_a25_d100", neurons=128, dropout=0.2, cycles=60, lr=0.0005,
          auto_weights=True, augmentation="all", script=None, val_key=None):
    body = {"mode": "visual", "visualLayers": [{"type": model, "neurons": neurons, "dropoutRate": dropout}],
            "trainingCycles": cycles, "learningRate": lr, "autoClassWeights": auto_weights,
            "augmentationPolicyImage": augmentation, "profileInt8": True, "selectedModelType": "int8",
            "trainTestSplit": 0.2}
    if val_key:                                       # grouped validation split on a metadata key
        body["customValidationMetadataKey"] = val_key
    if script:                                        # expert mode: train with this Keras script
        # Visual-mode fields in the job body make Edge Impulse regenerate the script, so send only
        # the expert script plus the core settings, and store the script in the project first.
        body = {"mode": "expert", "script": Path(script).read_text(), "trainingCycles": cycles, "learningRate": lr,
                "autoClassWeights": auto_weights, "profileInt8": True, "selectedModelType": "int8", "trainTestSplit": 0.2}
        E.request("POST", f"/training/keras/{LEARN_ID}", body={"mode": "expert", "script": body["script"]})
    r = E.request("POST", f"/jobs/train/keras/{LEARN_ID}", body=body)
    if script:                                        # refuse to continue if the flip came back
        stored = E.request("GET", f"/training/keras/{LEARN_ID}")
        if stored.get("mode") != "expert" or stored.get("script") != body["script"]:
            E.request("POST", f"/jobs/{r['id']}/cancel")
            raise SystemExit("expert script was not kept by Edge Impulse; training job cancelled")
    st = wait_job(r["id"], poll=30, timeout=3900, label="train")
    return r["id"], st, body


def metrics():
    m = E.request("GET", f"/training/keras/{LEARN_ID}/metadata")
    out = {"classNames": m.get("classNames")}
    for mm in m.get("modelValidationMetrics") or []:
        v = mm["type"]
        out[f"val_acc_{v}"] = mm.get("accuracy")
        out[f"confusion_{v}"] = mm.get("confusionMatrix")
        for p in mm.get("onDevicePerformance") or []:
            if p.get("mcu") == TARGET_MCU:
                out[f"{v}_ram"] = p["eon"]["ramRequired"]
                out[f"{v}_flash"] = p["eon"]["romRequired"]
                out[f"{v}_latency_ms"] = p.get("latency")
                out[f"{v}_has_performance"] = p.get("hasPerformance")
    if not out.get("int8_has_performance"):
        out.update(profile_int8())
    return out


def profile_int8():
    """Studio sometimes skips the on-device estimate; profile the int8 model for the Nano directly."""
    model = E.request("GET", f"/learn-data/{LEARN_ID}/model/tflite-int8", raw=True)
    r = E.request("POST", "/jobs/profile-tflite",
                  body={"tfliteFileBase64": base64.b64encode(model).decode(), "device": TARGET_MCU})
    wait_job(r["id"], label="profile")
    res = E.request("GET", f"/jobs/profile-tflite/{r['id']}/result")
    return {"int8_ram": res["memory"]["eon"]["ram"], "int8_flash": res["memory"]["eon"]["rom"],
            "int8_latency_ms": res.get("timePerInferenceMs"), "int8_profiled_separately": True}


def run(run_no, change, features=True, eval_unogo=False, dev_crop=None, dev_split="dev", **cfg):
    rec = {"run": run_no, "change": change, "config": cfg, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    if features:
        fs = generate_features()
        rec["features_ok"] = fs.get("finishedSuccessful")
    tid, st, body = train(**cfg)
    rec.update(train_job=tid, train_ok=st.get("finishedSuccessful"), train_s=round(time.time() - t0))
    if not st.get("finishedSuccessful"):
        rec["log_tail"] = job_log(tid, 60)[-2000:]
    else:
        rec.update(metrics())
        acc, out = eval_dev("int8", split=dev_split, crop=dev_crop)
        rec["dev_crop"] = dev_crop
        rec["dev_split"] = dev_split
        rec["project"] = E.project_id()
        rec["dev_acc_int8"] = acc
        if dev_crop:                                  # also the uncropped DEV photos, for comparison
            acc_u, out_u = eval_dev("int8")
            rec.update(dev_uncropped_acc_int8=acc_u, dev_uncropped_n=len(out_u),
                       dev_uncropped_errors=[(i, t, p) for i, t, p in out_u if t != p])
        rec["dev_n"] = len(out)
        rec["dev_errors"] = [(i, t, p) for i, t, p in out if t != p]
        acc2, out2 = eval_dev("int8", split="dev_unogo") if eval_unogo else (None, [])
        if out2:
            rec["dev_unogo_acc_int8"] = acc2
            rec["dev_unogo_n"] = len(out2)
            rec["dev_unogo_results"] = out2
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    short = {k: rec.get(k) for k in ("run", "change", "train_ok", "train_s", "val_acc_float32", "val_acc_int8",
                                      "dev_acc_int8", "dev_uncropped_acc_int8", "int8_ram", "int8_flash", "int8_latency_ms")}
    print(json.dumps(short), flush=True)
    return rec


if __name__ == "__main__" and sys.argv[1] == "run":
    args = json.loads(sys.argv[2])
    run(**args)


FINAL = Path(__file__).resolve().parent.parent / "reports" / "final_test.json"


def final_test(variant="int8", campaign="1"):
    """The single run on the 68 real test photos: Edge Impulse model testing, then top-1 with no threshold.

    Refuses to run twice: reports/final_test.json is the record of every run.
    """
    runs = json.loads(FINAL.read_text()) if FINAL.exists() else []
    if any(x.get("acc") is not None and str(x.get("campaign", "1")) == campaign for x in runs):
        raise SystemExit(f"final test already run {len(runs)} time(s); see {FINAL}")
    r = E.request("POST", "/jobs/classify", body={"modelVariants": [variant]})
    wait_job(r["id"], poll=15, label="model-testing")
    res = E.request("GET", "/classify/all/result", {"variant": variant, "featureExplorerOnly": "false"})
    rows = []
    for s in res.get("result", []):
        cls = s["classifications"][0]["result"][0]
        scores = {k: v for k, v in cls.items() if isinstance(v, (int, float))}
        rows.append({"id": s["sample"]["id"], "true": s["sample"]["label"], "pred": max(scores, key=scores.get),
                     "score": max(scores.values())})
    acc = sum(x["true"] == x["pred"] for x in rows) / max(len(rows), 1)
    runs.append({"campaign": campaign, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "variant": variant, "n": len(rows), "acc": acc,
                 "job": r["id"], "rows": rows})
    FINAL.write_text(json.dumps(runs, indent=1))
    print(json.dumps({"n": len(rows), "acc": acc}))
    return rows


if __name__ == "__main__" and sys.argv[1] == "final-test":
    final_test(campaign=sys.argv[2] if len(sys.argv) > 2 else "1")


EXTRA = Path(__file__).resolve().parent.parent / "reports" / "extra_tests.json"
EXTRA_SETS = {"unogo_heldout": ("split", "dev_unogo"), "external": ("source", "testing_autolabeling")}


def extra_test(name, variant="int8", campaign="3"):
    """One run of an extra test set (disabled samples, picked by metadata), per-sample classify. Refuses twice."""
    key, val = EXTRA_SETS[name]
    runs = json.loads(EXTRA.read_text()) if EXTRA.exists() else []
    if any(x["name"] == name and x["campaign"] == campaign for x in runs):
        raise SystemExit(f"extra test {name} already run for campaign {campaign}; see {EXTRA}")
    from concurrent.futures import ThreadPoolExecutor
    data = E.all_samples()
    sel = [s for s in data["training"] if (s.get("metadata") or {}).get(key) == val]
    if name == "external" and any(s.get("isDisabled") is False for s in sel):
        raise SystemExit("external crops must be disabled (not trained on) before testing")

    def one(s):
        try:
            return {"id": s["id"], "true": s["label"], "pred": classify(s["id"], variant)[0]}
        except Exception as e:
            return {"id": s["id"], "true": s["label"], "pred": f"ERROR {str(e)[:80]}"}
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, sel))
    acc = sum(x["true"] == x["pred"] for x in rows) / max(len(rows), 1)
    runs.append({"name": name, "campaign": campaign, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "variant": variant, "n": len(rows), "acc": acc, "rows": rows})
    EXTRA.write_text(json.dumps(runs, indent=1))
    print(json.dumps({"name": name, "n": len(rows), "acc": acc}))


if __name__ == "__main__" and sys.argv[1] == "extra-test":
    extra_test(sys.argv[2])
