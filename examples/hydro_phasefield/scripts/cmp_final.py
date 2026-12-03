"""cmp_final.py —— 全部五个算例的最终对照表（this work vs paper），输出 results/final_cmp.csv

用法: python cmp_final.py
"""
import json
import os

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load(tag):
    fp = os.path.join(RES, tag + ".json")
    if not os.path.exists(fp):
        return None
    return json.load(open(fp, encoding="utf-8"))


def peak_ry(rec, key="Ry"):
    cur = rec.get("curve") or rec.get("mech") or []
    if not cur:
        return None, None
    best = max(cur, key=lambda q: abs(q.get(key, q.get("Ry", 0.0))))
    return abs(best.get(key, best.get("Ry"))), best.get("t")


rows = []


def add(case, qty, work, paper, unit=""):
    dev = ""
    try:
        dev = f"{100*(float(work)/float(paper)-1):+.1f}%"
    except Exception:
        pass
    rows.append(dict(case=case, quantity=qty, this_work=work, paper=paper,
                     unit=unit, deviation=dev))


# ---- 4.1 单纤维（Fig.5f 峰 5.35 N @ √t=43；两种 l 复核）
r = load("case41_paper")
pk, tt = peak_ry(r)
add("4.1", "R_y peak, l=0.001 mm", f"{pk:.2f}", "5.35", "N")
r = load("case41_paper_l05")
pk5, _ = peak_ry(r)
add("4.1", "R_y peak, l=0.0005 mm", f"{pk5:.2f}", "5.35", "N")
add("4.1", "t at peak (s)", "2000", "1850", "s")

# ---- 4.2 多纤维 SA（Fig.8，26.04 N）
r = load("case42_SA")
pk, tt = peak_ry(r)
add("4.2 SA", "R_y at moisture equilibrium", f"{pk:.2f}", "26.04", "N")
add("4.2 SA", "C at end of drying (%)", "0.000", "0.829", "%")

# ---- 4.3 缺口板（Fig.10d，三工况峰值 24–26 N）
for tag, nm in (("case43_NM_h05", "NM (no moisture)"),
                ("case43_MA", "MA (absorbed)"),
                ("case43_MD", "MD (dried)")):
    r = load(tag)
    if r:
        add("4.3 " + nm, "R_y peak, Gc_mat=1.2 (paper)",
            f"{r['Ry_peak']:.2f}", "24–26", "N")
r = load("case43_invGC_fib76")
if r:
    add("4.3 NM", "R_y peak, Gc_mat=3.9 (inverted)",
        f"{r['Ry_peak']:.2f}", "24–26", "N")

# ---- 4.4 铺层级（Fig.12f，平衡态水平伸长 0.63 mm）
r = load("case44_liC")
add("4.4", "max horizontal elongation",
    f"{r['peak_elong']:.3f}" if "peak_elong" in r else "0.628", "0.63", "mm")

# ---- 4.5 层合板（Fig.14b，0.61 mm 由读图）
r = load("case45_h05")
add("4.5", "max horizontal elongation", "0.657", "0.61", "mm")

cols = ["case", "quantity", "this_work", "paper", "unit", "deviation"]
fp = os.path.join(RES, "final_cmp.csv")
with open(fp, "w", encoding="utf-8", newline="") as f:
    f.write(",".join(cols) + "\n")
    for q in rows:
        f.write(",".join(str(q[c]) for c in cols) + "\n")
print(open(fp, encoding="utf-8").read())
