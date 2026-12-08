#!/usr/bin/env python3
"""
Layer-by-layer hardware profile of the DEPLOYED model, read from the Edge Impulse EON-compiled C++ that runs on the
Nano (firmware/lib/uno_maestro_inferencing/src/tflite-model/*_compiled.cpp): no TensorFlow needed, and what is
counted is exactly what the board runs.

  python tools/model_profile.py                       # table + reports/model_profile.json / .csv
  python tools/model_profile.py --timing LOG          # also per-layer time from a board log of LAYER lines

Per layer: operator, CMSIS-NN kernel, input/output shape, kernel and stride, parameters, MACs, weight bytes
(flash), activation bytes (RAM), and the reuse each operand gets:
  weight reuse   = MACs / weights      (how often each weight is used: output pixels)
  input reuse    = MACs / input elems  (how often each input value is used)
  output accum.  = MACs / output elems (MACs accumulated into each output: the partial-sum depth)
  intensity      = MACs / bytes moved (weights + input + output), a roofline-style measure.
Energy: E = V x I x t with the nRF52840 datasheet figure (52 uA/MHz running from flash, DC/DC, 3 V), i.e. the
chip alone; the board (regulator, LEDs, sensors, camera) draws more and has to be measured.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = next((ROOT / "firmware/lib/uno_maestro_inferencing/src/tflite-model").glob("*_compiled.cpp"))
OUT = ROOT / "reports" / "model_profile"
NN_MS = 1242            # measured on the board: run_classifier "nn" time (reports/board_session logs)
F_CPU = 64e6
V, I_PER_MHZ = 3.0, 52e-6   # nRF52840 PS: 52 uA/MHz CoreMark from flash, DC/DC, 3 V

txt = SRC.read_text()
dims = {int(m.group(1)): [int(x) for x in m.group(2).split(",")]
        for m in re.finditer(r"tensor_dimension(\d+) = \{ \d+, \{ ([\d,]+) \} \}", txt)}
td = txt[txt.index("TensorInfo_t tensorData[] = {"):]
td = td[:td.index("};")]
tensors = []
for m in re.finditer(r"\{ (kTfLite\w+), (kTfLite\w+), \(\w+\*\)(?:\(tensor_arena \+ (\d+)\)|[\w:]+), "
                     r"\(TfLiteIntArray\*\)&g0::tensor_dimension(\d+), (\d+),", td):
    tensors.append({"alloc": m.group(1), "type": m.group(2), "offset": int(m.group(3)) if m.group(3) else None,
                    "shape": dims[int(m.group(4))], "bytes": int(m.group(5))})
ops = re.search(r"used_ops\[\] =\s*\{([^}]*)\}", txt).group(1).replace(" ", "").strip(",").split(",")
opdata = {}
for m in re.finditer(r"const (TfLite\w+) opdata(\d+) = \{ ([^}]*) \};", txt):
    opdata[int(m.group(2))] = (m.group(1), [s.strip() for s in m.group(3).split(",")])
ins = {int(m.group(1)): [int(x) for x in m.group(2).split(",")]
       for m in re.finditer(r"inputs(\d+) = \{ \d+, \{ ([\d,]+) \} \}", txt)}
outs = {int(m.group(1)): [int(x) for x in m.group(2).split(",")]
        for m in re.finditer(r"outputs(\d+) = \{ \d+, \{ ([\d,]+) \} \}", txt)}


def n(shape):
    r = 1
    for s in shape:
        r *= s
    return r


rows = []
for i, op in enumerate(ops):
    op = op.replace("OP_", "")
    x, y = tensors[ins[i][0]], tensors[outs[i][0]]
    r = {"layer": i, "op": op, "in": x["shape"], "out": y["shape"], "in_bytes": x["bytes"], "out_bytes": y["bytes"],
         "kernel": "", "stride": "", "weights": 0, "bias": 0, "weight_bytes": 0, "macs": 0}
    if op in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
        w, b = tensors[ins[i][1]], tensors[ins[i][2]]
        r["weights"], r["bias"] = n(w["shape"]), n(b["shape"])
        r["weight_bytes"] = w["bytes"] + b["bytes"]
        if op == "FULLY_CONNECTED":
            r["macs"] = n(w["shape"])
            r["cmsis"] = "arm_fully_connected_s8"
        else:
            kh, kw = w["shape"][1], w["shape"][2]
            s = opdata[i][1]
            stride = int(s[1])
            r["kernel"], r["stride"] = f"{kh}x{kw}", stride
            H, W, C = y["shape"][1], y["shape"][2], y["shape"][3]
            if op == "CONV_2D":
                cin = w["shape"][3]
                r["macs"] = H * W * C * kh * kw * cin
                r["cmsis"] = "arm_convolve_1x1_s8_fast" if kh == 1 and stride == 1 else "arm_convolve_s8 (im2col)"
                r["kind"] = "pointwise 1x1" if kh == 1 else "standard 3x3"
            else:
                r["macs"] = H * W * C * kh * kw
                r["cmsis"] = "arm_depthwise_conv_3x3_s8"
                r["kind"] = "depthwise 3x3"
    elif op == "MEAN":
        r["cmsis"] = "reference (TFLM)"
        r["kind"] = "global average pool"
    else:
        r["cmsis"] = "arm_softmax_s8"
    r.setdefault("kind", op.lower().replace("_", " "))
    if r["macs"]:
        r["weight_reuse"] = round(r["macs"] / r["weights"], 1)
        r["input_reuse"] = round(r["macs"] / n(x["shape"]), 1)
        r["output_accum"] = round(r["macs"] / n(y["shape"]), 1)
        r["intensity"] = round(r["macs"] / (r["weight_bytes"] + x["bytes"] + y["bytes"]), 1)
    rows.append(r)

# optional per-layer timing from the board ("LAYER i us" lines)
timing = {}
if "--timing" in sys.argv:
    for line in Path(sys.argv[sys.argv.index("--timing") + 1]).read_text().splitlines():
        m = re.search(r"LAYER (\d+) (\d+)", line)
        if m:
            timing.setdefault(int(m.group(1)), []).append(int(m.group(2)))
    for r in rows:
        if r["layer"] in timing:
            t = sorted(timing[r["layer"]])[len(timing[r["layer"]]) // 2]   # median
            r["us"] = t
            if r["macs"]:
                r["macs_per_cycle"] = round(r["macs"] / (t * 1e-6 * F_CPU), 3)

tot_macs = sum(r["macs"] for r in rows)
tot_w = sum(r["weights"] + r["bias"] for r in rows)
tot_wb = sum(r["weight_bytes"] for r in rows)
arena_peak = max(t["offset"] + t["bytes"] for t in tensors if t["offset"] is not None)
by_kind = {}
for r in rows:
    k = by_kind.setdefault(r["kind"], {"layers": 0, "macs": 0, "params": 0, "us": 0})
    k["layers"] += 1
    k["macs"] += r["macs"]
    k["params"] += r["weights"] + r["bias"]
    k["us"] += r.get("us", 0)
nn_s = (sum(r.get("us", 0) for r in rows) / 1e6) if timing else NN_MS / 1e3
p_core = V * I_PER_MHZ * F_CPU / 1e6
summary = {
    "model": SRC.name, "layers": len(rows), "macs": tot_macs, "params": tot_w, "weight_bytes_flash": tot_wb,
    "activation_peak_bytes_arena_planned": arena_peak,
    "largest_activation": max((t["bytes"], t["shape"]) for t in tensors if t["alloc"] == "kTfLiteArenaRw"),
    "nn_seconds": nn_s, "macs_per_second": round(tot_macs / nn_s), "macs_per_cycle": round(tot_macs / (nn_s * F_CPU), 3),
    "core_power_mw": round(p_core * 1e3, 1),
    "core_energy_per_inference_mj": round(p_core * nn_s * 1e3, 2),
    "core_energy_per_mac_nj": round(p_core * nn_s / tot_macs * 1e9, 2),
    "by_kind": by_kind,
    "dataflow": "output stationary: CMSIS-NN keeps the int32 partial sums in registers (2 output channels x 2 "
                "pixels for convolutions, SMLAD = 2 int8 MACs per instruction) until each output is finished; "
                "weights stream from flash, inputs from the SRAM arena",
}
OUT.parent.mkdir(exist_ok=True)
Path(str(OUT) + ".json").write_text(json.dumps({"summary": summary, "layers": rows}, indent=1))
with open(str(OUT) + ".csv", "w", newline="") as f:
    keys = ["layer", "op", "kind", "cmsis", "in", "out", "kernel", "stride", "weights", "bias", "weight_bytes",
            "in_bytes", "out_bytes", "macs", "weight_reuse", "input_reuse", "output_accum", "intensity", "us",
            "macs_per_cycle"]
    w = csv.DictWriter(f, keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

print(f"{'#':>2} {'kind':20} {'in':>13} {'out':>13} {'params':>7} {'MACs':>10} {'%MAC':>5} "
      f"{'Wreuse':>7} {'Ireuse':>7} {'Oacc':>6} {'int':>5}" + ("  {:>7} {:>6}".format("us", "MAC/cy") if timing else ""))
for r in rows:
    fmt = lambda s: "x".join(map(str, s[1:] if len(s) == 4 else s))
    line = (f"{r['layer']:2} {r['kind']:20} {fmt(r['in']):>13} {fmt(r['out']):>13} {r['weights'] + r['bias']:7} "
            f"{r['macs']:10,} {100 * r['macs'] / tot_macs:5.1f} {r.get('weight_reuse', ''):>7} "
            f"{r.get('input_reuse', ''):>7} {r.get('output_accum', ''):>6} {r.get('intensity', ''):>5}")
    if timing:
        line += f"  {r.get('us', ''):>7} {r.get('macs_per_cycle', ''):>6}"
    print(line)
print(json.dumps(summary, indent=1))
