#!/usr/bin/env python3
"""
Upload the personally collected original images to the Edge Impulse project uno_maestro (1184383).

  python tools/maestro_upload.py build    # local only: reports/maestro_manifest.json (2,813 rows)
  python tools/maestro_upload.py check    # key -> project must be 1184383 / uno_maestro; list its samples
  python tools/maestro_upload.py upload   # re-check, upload each file (label + metadata), disable it
  python tools/maestro_upload.py verify   # every sample vs local sha256, label, metadata, disabled

Key: EDG_UNO_MAESTRO_KEY, read from the environment or a login shell; sent only as the x-api-key header,
never printed or written. Local files are only read. No other project is contacted.

Every sample is uploaded to the training category and disabled straight away: Edge Impulse has no
unassigned category, and disabled samples are excluded from training (the project also has no impulse).
The split is done later by the user.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "reports" / "maestro_manifest.json"
REPORT = ROOT / "reports" / "maestro_upload_report.json"
PROJECT_ID, PROJECT_NAME = 1184383, "uno_maestro"
STUDIO = "https://studio.edgeimpulse.com/v1/api"
INGEST = "https://ingestion.edgeimpulse.com/api/training/files"
_KEY = None


# ---------------------------------------------------------------- key and HTTP

def key():
    global _KEY
    if _KEY:
        return _KEY
    k = os.environ.get("EDG_UNO_MAESTRO_KEY", "")
    if not k:
        m = "__K__"
        out = subprocess.run(["zsh", "-lic", f'print -rn -- "{m}$EDG_UNO_MAESTRO_KEY"'],
                             capture_output=True, text=True).stdout
        k = out.split(m, 1)[1].strip() if m in out else ""
    if not k:
        sys.exit("EDG_UNO_MAESTRO_KEY is not set (add `export EDG_UNO_MAESTRO_KEY=...` to ~/.zshrc).")
    _KEY = k
    return k


def clean(s):
    return str(s).replace(key(), "<key>")


def http(method, url, body=None, headers=None, retries=4):
    h = {"x-api-key": key(), "Accept": "application/json", **(headers or {})}
    data = body
    if isinstance(body, dict):
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    for a in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=h, method=method)
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            msg = e.read()[:300]
            if e.code in (429, 500, 502, 503, 504) and a < retries - 1:
                time.sleep(2 ** a)
                continue
            raise RuntimeError(clean(f"{method} {url}: HTTP {e.code} {msg!r}")) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if a < retries - 1:
                time.sleep(2 ** a)
                continue
            raise RuntimeError(clean(f"{method} {url}: {e}")) from None


def api(method, path, body=None, **params):
    q = ("?" + urllib.parse.urlencode(params)) if params else ""
    return http(method, f"{STUDIO}/{PROJECT_ID}{path}{q}", body)


def verify_project():
    ps = http("GET", f"{STUDIO}/projects")["projects"]
    if len(ps) != 1 or ps[0]["id"] != PROJECT_ID or ps[0]["name"] != PROJECT_NAME:
        sys.exit(f"refusing: the key opens {[(p['id'], p['name']) for p in ps]}, "
                 f"expected [({PROJECT_ID}, '{PROJECT_NAME}')]")
    return ps[0]


def list_samples():
    out = []
    for cat in ("training", "testing", "anomaly"):
        off = 0
        while True:
            try:
                r = api("GET", "/raw-data", category=cat, limit=500, offset=off, includeDisabled="both")
            except RuntimeError:
                if cat == "anomaly":
                    break
                raise
            if "samples" not in r:
                if cat == "anomaly":
                    break
                raise RuntimeError(f"listing {cat} failed: {r.get('error')}")
            out += r["samples"]
            off += len(r["samples"])
            if not r["samples"] or off >= r["totalCount"]:
                break
    return out


# ---------------------------------------------------------------- manifest (local only)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_build():
    import cv2
    rows = []
    # 1. standard-deck own photos (359 originals; augmented copies excluded)
    s = json.loads((ROOT / "crop" / "set.json").read_text())
    own = [x for x in s if x["source"] == "own" and not (x["metadata"] or {}).get("aug")]
    plan = json.loads((ROOT / "reports" / "val_groups_plan.json").read_text())["assign"]
    ordered = sorted(own, key=lambda x: x["id"])
    # colour: byte-identical download of the same photo from the first project (1182818) + its checked label
    prop = {r["sample_id"]: r["proposed_label"] for r in csv.DictReader(open(ROOT / "review" / "labels_proposed.csv"))}
    first = {}
    for f in (ROOT / "review" / "unlabeled").glob("*.jpg"):
        first[sha(f)] = f.stem
    for x in ordered:
        p = ROOT / "crop" / "orig" / f"{x['id']}.jpg"
        h = sha(p)
        m = {"source": "own_standard_photos", "deck": "standard", "previous_role": x["role"],
             "original_project": "1182926", "original_id": str(x["id"])}
        pl = prop.get(first.get(h, ""), "")
        c = pl.split("_")[0] if pl.split("_")[0] in ("red", "yellow", "green", "blue") else ""
        if pl.startswith(("wild", "plus_four", "shuffle")):
            c = "black"
        if c:
            m["colour"] = c
            m["first_project_id"] = first[h]
        g = plan.get(str(x["id"]))
        if g:
            m["capture_group"], m["capture_group_quality"] = g, "capture_time_burst"
        else:  # DEV / test photos: same label as both neighbours in sample-ID (shot) order -> that burst
            i = ordered.index(x)
            nb = [y for y in (next((ordered[j] for j in range(i - 1, -1, -1) if str(ordered[j]["id"]) in plan), None),
                              next((ordered[j] for j in range(i + 1, len(ordered)) if str(ordered[j]["id"]) in plan),
                                   None)) if y]
            cand = {plan[str(y["id"])] for y in nb if y["label"] == x["label"]}
            if len(cand) == 1 and x["role"] == "dev":
                m["capture_group"], m["capture_group_quality"] = cand.pop(), "inferred_from_id_order"
            else:
                m["capture_group_quality"] = "unknown"
        rows.append({"path": str(p.relative_to(ROOT)), "label": x["label"], "meta": m})
    # 2. UNO Go! photos (2,132)
    for f in json.loads((ROOT / "go" / "unogo" / "info.labels").read_text())["files"]:
        md = f["metadata"]
        m = {"source": "unogo_photos", "deck": "uno_go", "colour": md["colour"],
             "previous_role": md.get("split", "train"), "capture_group": f"go_r{md['run']}",
             "capture_group_quality": "card_run", "run": md["run"], "group": md["group"],
             "previous_val_group": md.get("val_group", ""), "label_conf": md.get("label_conf", ""),
             "original_project": md["parent_project"], "original_id": md["parent_id"]}
        rows.append({"path": f"go/unogo/{f['path']}", "label": f["label"]["label"], "meta": m})
    # 3. UNO Go! test batch (243; tested once on U4, later DEV v2)
    for f in json.loads((ROOT / "go" / "test_s2" / "info.labels").read_text())["files"]:
        md = f["metadata"]
        m = {"source": "unogo_test_photos", "deck": "uno_go", "colour": md["colour"],
             "previous_role": "test_unogo_s2_then_dev_v2", "capture_group": md["burst"],
             "capture_group_quality": "capture_time_burst", "capture_time": md["capture_time"],
             "file": md["file"], "batch": md["batch"]}
        rows.append({"path": f"go/test_s2/{f['path']}", "label": f["label"]["label"], "meta": m})
    # 4. Nano 33 BLE Sense captures (79)
    split = json.loads((ROOT / "reports" / "nano_split.json").read_text())[-1]
    held = set(split["nano_test_ids"])
    for r in csv.DictReader(open(ROOT / "reports" / "nano_cam_cards.csv")):
        m = {"source": "nano_cam", "deck": "uno_go", "device": "nano33ble_cam", "colour": r["colour"],
             "card": f"{r['colour']}_{r['symbol']}", "frame": r["frame"],
             "captured": r["added"].replace("T", " ")[:19] + " UTC",
             "previous_role": "nano_test" if int(r["id"]) in held else "train",
             "capture_group": f"nano_{r['colour']}_{r['symbol']}", "capture_group_quality": "card",
             "original_project": "1183917", "original_id": r["id"]}
        if r["note"]:
            m["note"] = r["note"]
        rows.append({"path": f"go/nano_cam/{r['id']}.jpg", "label": r["symbol"], "meta": m})
    for r in rows:
        p = ROOT / r["path"]
        r["sha256"] = sha(p)
        im = cv2.imread(str(p))
        if im is None:
            sys.exit(f"unreadable: {r['path']}")
        r["size"] = f"{im.shape[1]}x{im.shape[0]}"
        if "colour" in r["meta"] and r["meta"]["source"] != "own_standard_photos":
            r["meta"]["card"] = r["meta"].get("card", f"{r['meta']['colour']}_{r['label']}")
        r["meta"]["sha256"] = r["sha256"]
        r["upload_name"] = f"{r['meta']['source']}_{Path(r['path']).stem}.jpg"
        r["meta"] = {k: str(v) for k, v in r["meta"].items() if str(v) != ""}
    dup = [h for h, n in Counter(r["sha256"] for r in rows).items() if n > 1]
    names = [n for n, k in Counter(r["upload_name"] for r in rows).items() if k > 1]
    if len(rows) != 2813 or dup or names:
        sys.exit(f"manifest check failed: {len(rows)} rows, {len(dup)} duplicate hashes, {len(names)} duplicate names")
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    if old and any(r.get("sample_id") for r in old["rows"]):
        sys.exit(f"{MANIFEST} already records uploads; refusing to rebuild")
    MANIFEST.write_text(json.dumps({"project": PROJECT_ID, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "rows": rows}, indent=1))
    print(len(rows), "rows;", dict(Counter(r["meta"]["source"] for r in rows)))
    print("classes:", len({r["label"] for r in rows}), dict(sorted(Counter(r["label"] for r in rows).items())))
    print("own_standard_photos colour:", dict(Counter(r["meta"].get("colour", "unknown") for r in rows
                                                      if r["meta"]["source"] == "own_standard_photos")),
          "| capture_group:", dict(Counter(r["meta"]["capture_group_quality"] for r in rows
                                           if r["meta"]["source"] == "own_standard_photos")))


# ---------------------------------------------------------------- upload / verify

def save(man):
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(man, indent=1))
    tmp.replace(MANIFEST)


def cmd_check():
    p = verify_project()
    ss = list_samples()
    print(f"project {p['id']} '{p['name']}' ok | samples: {len(ss)} "
          f"{dict(Counter((s['category'], s['isDisabled']) for s in ss))}")
    return ss


def multipart(name, data):
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"data\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def upload_one(r):
    body, ct = multipart(r["upload_name"], (ROOT / r["path"]).read_bytes())
    res = http("POST", INGEST, body, {"Content-Type": ct, "x-label": r["label"],
                                      "x-metadata": json.dumps(r["meta"]), "x-disallow-duplicates": "1"},
               retries=1)
    f = (res.get("files") or [{}])[0]
    if not res.get("success") or not f.get("success") or not f.get("sampleId"):
        raise RuntimeError(f"ingestion refused {r['upload_name']}: {clean(json.dumps(res))[:300]}")
    sid = f["sampleId"]
    api("POST", f"/raw-data/{sid}/disable")
    return sid


def cmd_upload():
    man = json.loads(MANIFEST.read_text())
    rows = man["rows"]
    verify_project()                                   # immediately before upload
    ss = list_samples()
    known = {r["sha256"]: r for r in rows}
    recorded = {r["sample_id"] for r in rows if r.get("sample_id")}
    strange = [s["id"] for s in ss if s["id"] not in recorded or s["sha256Hash"] not in known]
    if strange:
        sys.exit(f"refusing: the project holds {len(strange)} samples this manifest did not upload, e.g. {strange[:5]}")
    todo = [r for r in rows if not r.get("sample_id")]
    print(f"project {PROJECT_ID} '{PROJECT_NAME}' verified; {len(ss)} samples already uploaded by this manifest; "
          f"uploading {len(todo)}")
    if not todo:
        return
    # pilot: one file end to end before the rest
    first, rest = todo[0], todo[1:]
    first["sample_id"], first["uploaded"] = upload_one(first), time.strftime("%Y-%m-%d %H:%M:%S")
    save(man)
    s = api("GET", f"/raw-data/{first['sample_id']}")["sample"]
    if s["sha256Hash"] != first["sha256"] or s["label"] != first["label"] or not s["isDisabled"]:
        sys.exit(f"pilot sample {first['sample_id']} does not match (hash/label/disabled); stopping")
    print("pilot ok:", first["upload_name"], "->", first["sample_id"])
    failed = []

    def one(r):
        try:
            r["sample_id"], r["uploaded"] = upload_one(r), time.strftime("%Y-%m-%d %H:%M:%S")
        except Exception as e:                         # recorded and reported, never skipped silently
            r["error"] = clean(e)[:300]
            failed.append(r)

    done = 1
    with ThreadPoolExecutor(6) as ex:
        for k in range(0, len(rest), 120):
            list(ex.map(one, rest[k:k + 120]))
            done += len(rest[k:k + 120])
            save(man)
            print(f"  {done}/{len(todo)} processed, {len(failed)} failed", flush=True)
    save(man)
    print(f"upload finished: {len(todo) - len(failed)} ok, {len(failed)} failed")
    for r in failed[:20]:
        print("  FAILED", r["path"], r["error"])


def cmd_verify():
    man = json.loads(MANIFEST.read_text())
    rows = man["rows"]
    verify_project()
    ss = {s["id"]: s for s in list_samples()}
    full = {}

    def get(sid):
        full[sid] = api("GET", f"/raw-data/{sid}")["sample"]

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, list(ss)))
    problems = []
    for r in rows:
        sid = r.get("sample_id")
        s = full.get(sid)
        if not s:
            problems.append((r["path"], "not uploaded" if not sid else f"sample {sid} missing in project"))
            continue
        md = s.get("metadata") or {}
        checks = {"sha256": s["sha256Hash"] == r["sha256"], "label": s["label"] == r["label"],
                  "disabled": s["isDisabled"], "category": s["category"] == "training",
                  "metadata": all(md.get(k) == v for k, v in r["meta"].items())}
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            problems.append((r["path"], f"sample {sid}: {bad}"))
    extra = sorted(set(ss) - {r.get("sample_id") for r in rows})
    dup = [h for h, n in Counter(s["sha256Hash"] for s in full.values()).items() if n > 1]
    ok = [r for r in rows if r.get("sample_id") in full]
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "project": PROJECT_ID, "name": PROJECT_NAME,
           "manifest_rows": len(rows), "samples_in_project": len(ss), "verified_ok": len(rows) - len(problems),
           "problems": problems, "extra_samples": extra, "duplicate_hashes_in_project": dup,
           "category_disabled": dict(Counter(f"{s['category']}/{'disabled' if s['isDisabled'] else 'enabled'}"
                                             for s in full.values())),
           "by_source": dict(Counter(r["meta"]["source"] for r in ok)),
           "by_class": dict(sorted(Counter(r["label"] for r in ok).items())),
           "by_source_class": {src: dict(sorted(Counter(r["label"] for r in ok if r["meta"]["source"] == src).items()))
                               for src in sorted({r["meta"]["source"] for r in ok})}}
    REPORT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_source_class"}, indent=1)[:4000])


if __name__ == "__main__":
    {"build": cmd_build, "check": cmd_check, "upload": cmd_upload, "verify": cmd_verify}[sys.argv[1]]()
