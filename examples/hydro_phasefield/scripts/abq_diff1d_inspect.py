# -*- coding: utf-8 -*-
"""abq_diff1d_inspect.py —— 诊断：看 diff1d.odb 里各帧 CONC 的量级与左右端点值

结果写到 results/diff1d_inspect.json（避免依赖 kernel stdout）。
"""
import json
import os
from odbAccess import openOdb

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
if not os.path.isdir(HERE):
    HERE = os.getcwd()
if not os.path.isdir(RES):
    RES = os.path.join(os.getcwd(), "..", "results")
p = os.path.join(HERE, "diff1d.odb")
out = {"odb": p, "exists": os.path.isfile(p), "steps": []}
if out["exists"]:
    odb = openOdb(p, readOnly=True)
    for sname, st in odb.steps.items():
        rec = {"step": sname, "nframes": len(st.frames), "domain": str(st.domain), "frames": []}
        for k, fr in enumerate(st.frames):
            keys = list(fr.fieldOutputs.keys())
            o = {"t": fr.frameValue, "keys": keys}
            if "CONC" in keys:
                fo = fr.fieldOutputs["CONC"]
                vals = [float(v.data) for v in fo.values]
                o["conc_min"] = min(vals)
                o["conc_max"] = max(vals)
                o["n"] = len(vals)
                o["loc"] = str(fo.locations)
            if k in (0, 1, 2, len(st.frames) - 1):
                rec["frames"].append(o)
        out["steps"].append(rec)
    odb.close()
f = open(os.path.join(RES, "diff1d_inspect.json"), "w")
json.dump(out, f, indent=1)
f.close()
