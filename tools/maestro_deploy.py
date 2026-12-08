#!/usr/bin/env python3
"""
Export the live uno_maestro (1184383) model as an Arduino library (int8, EON compiler) for the Nano firmware.

  python tools/maestro_deploy.py build <run> <model_created>
      e.g. build run6 2026-12-06T21:40:00.000Z   (model_created: GET /training/keras/3/metadata "created")
  python tools/maestro_deploy.py timing     # add per-layer timing to the library already unpacked

Refuses unless the live model's "created" matches (so the exported model is the one evaluated). Then:
  - downloads firmware/lib/uno_maestro_inferencing.zip and unpacks it to firmware/lib/uno_maestro_inferencing/;
  - reads the EON model's tensor arena size (CMSIS-NN build) and checks the layout the firmware relies on
    (input tensor at arena offset 0, 128x128x3 bytes; persistent buffers after every planned tensor);
  - writes firmware/uno_maestro_nano/model_info.h (MODEL_RUN, ARENA_BYTES) and reports/maestro_deploy_<run>.json.
Endpoints (SDK edgeimpulse_api 1.98.9): POST /jobs/build-ondevice-model?type=arduino
{"engine": "tflite-eon", "modelType": "int8"}, GET /deployment/download?type=arduino&modelType=int8&engine=tflite-eon.
"""
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import maestro_upload as M  # noqa: E402
import maestro_train as T  # noqa: E402

LIB = ROOT / "firmware" / "lib"
ZIP = LIB / "uno_maestro_inferencing.zip"
INFO = ROOT / "firmware" / "uno_maestro_nano" / "model_info.h"


def check_layout():
    src = next((LIB / "uno_maestro_inferencing" / "src" / "tflite-model").glob("tflite_learn_*_compiled.cpp")).read_text()
    m = re.search(r"#elif EI_CLASSIFIER_TFLITE_ENABLE_CMSIS_NN == 1\s*constexpr int kTensorArenaSize = (\d+);", src)
    arena = int(m.group(1))
    tensors = [(int(o), int(n)) for o, n in re.findall(
        r"tensor_arena \+ (\d+)\), \(TfLiteIntArray\*\)&g0::tensor_dimension\d+, (\d+),", src)]
    first_in = int(re.search(r"in_tensor_indices\[\] = \{\s*(\d+)", src).group(1))
    input_off, input_size = tensors[first_in]
    planned_end = max(o + n for o, n in tensors)
    ok = input_off == 0 and input_size == 128 * 128 * 3 and planned_end >= input_size and planned_end <= arena
    return {"arena_bytes": arena, "input_offset": input_off, "input_bytes": input_size,
            "planned_end": planned_end, "layout_ok": ok}


LAYER_TIMING = """
// --- added by tools/maestro_deploy.py: time of each layer of the last inference, in microseconds (the firmware
// prints them with the 'l' key; see tools/model_profile.py --timing) ---
#include "edge-impulse-sdk/porting/ei_classifier_porting.h"
uint32_t uno_layer_us[64];
uint32_t uno_layer_count = 0;
"""


def add_layer_timing():
    """Time every layer of the EON model (two timer reads per layer; nothing printed during inference)."""
    path = next((LIB / "uno_maestro_inferencing" / "src" / "tflite-model").glob("tflite_learn_*_compiled.cpp"))
    src = path.read_text()
    if "uno_layer_us" in src:
        return "already there"
    call = "    TfLiteStatus status = registrations[used_ops[i]].invoke(&ctx, &tflNodes[i]);"
    fn = re.search(r"TfLiteStatus tflite_learn_\w+_invoke\(\) \{", src)
    if src.count(call) != 1 or not fn:
        sys.exit("refusing: the EON invoke loop looks different; layer timing not added")
    src = src.replace(call, "    uint64_t uno_t0 = ei_read_timer_us();\n" + call +
                      "\n    if (i < 64) uno_layer_us[i] = (uint32_t)(ei_read_timer_us() - uno_t0);"
                      "\n    uno_layer_count = i + 1;")
    src = src[:fn.start()] + LAYER_TIMING + "\n" + src[fn.start():]
    path.write_text(src)
    return "added"


def cmd_build(run, created):
    M.verify_project()
    md = M.api("GET", "/training/keras/3/metadata")
    if md.get("created") != created:
        sys.exit(f"refusing: live model created {md.get('created')}, expected {created} ({run})")
    r = M.api("POST", "/jobs/build-ondevice-model", {"engine": "tflite-eon", "modelType": "int8"}, type="arduino")
    st = T.wait(r["id"], "build", poll=10, timeout=1800)
    if not st.get("finishedSuccessful"):
        print(T.stdout(r["id"])[-3000:])
        sys.exit("build failed")
    q = urllib.parse.urlencode({"type": "arduino", "modelType": "int8", "engine": "tflite-eon"})
    data = T.raw_get(f"/deployment/download?{q}")
    LIB.mkdir(parents=True, exist_ok=True)
    ZIP.write_bytes(data)
    shutil.rmtree(LIB / "uno_maestro_inferencing", ignore_errors=True)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(LIB)
    print("layer timing:", add_layer_timing())
    lay = check_layout()
    if not lay["layout_ok"]:
        sys.exit(f"refusing: model memory layout differs from what the firmware assumes: {lay}")
    INFO.write_text(
        "// model_info.h - written by tools/maestro_deploy.py for the exported Edge Impulse library; do not edit.\n"
        "#pragma once\n"
        f"#define MODEL_RUN \"{run}\"\n"
        f"#define ARENA_BYTES {lay['arena_bytes']}   // kTensorArenaSize (CMSIS-NN) of the EON model\n")
    rec = {"run": run, "model_created": md["created"], "classes": md["classNames"], "build_job": r["id"],
           "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "type": "arduino",
           "engine": "tflite-eon", "modelType": "int8", "zip": str(ZIP.relative_to(ROOT)),
           "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **lay}
    (ROOT / "reports" / f"maestro_deploy_{run}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["timing"]:
        sys.exit(print("layer timing:", add_layer_timing()))
    if sys.argv[1] != "build" or len(sys.argv) != 4:
        sys.exit(__doc__)
    cmd_build(sys.argv[2], sys.argv[3])
