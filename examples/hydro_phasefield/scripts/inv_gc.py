"""inv_gc.py —— Gc 反演闭环

LEFM 已给出：以 Table 1 的 Gc=1.2 N/mm、a0=W/2=0.05 mm，临界载荷上限约 13.9 N，
即论文 Fig.10d 的 24–26 N 用该参数组无法达到（扫描见 scan_a0.py）。
要 25 N 需 Gc≈3.9 N/mm（a0=0.05）或 a0≈0.018 mm（Gc=1.2）。

本脚本用相场正算验证第一条：令基体 Gc=3.9 N/mm，看峰值是否回到 24–26 N。
  (1) 无纤维  (2) 76 纤维（与 Fig.10 同构）
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case43 import run                            # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

for tag, nfib in (("nofib", 0), ("fib76", 76)):
    r = run(case="NM", h=0.001, l=0.001, nfib=nfib, seed=1, nmech=80,
            out=f"case43_invGC_{tag}", gc_mat=3.9, gc_int=0.213)
    print(f"[invGC {tag}] peak={r['Ry_peak']:.3f} N @ {r['delta_peak']:.4f} mm  "
          f"end={r['Ry_end']:.3f}  phimax={r['phimax']:.2f}")
    json.dump(dict(tag=tag, nfib=nfib, gc_mat=3.9, gc_int=0.213,
                   peak=r["Ry_peak"], delta_peak=r["delta_peak"]),
              open(os.path.join(RES, f"invGC_{tag}.json"), "w", encoding="utf-8"),
              indent=1)
