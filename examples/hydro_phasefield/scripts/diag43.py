"""diag43.py —— 诊断：算例 4.3 环境阶段相场损伤的空间位置

读 case43_MA_diag.json（仅 2 个力学步，φ 场≈环境阶段结束时的状态），
分析 φ 大的节点到最近纤维界面的距离分布，判断损伤是否被界面主导。
"""
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
W, H, RF = 0.1, 0.2, 0.005


def main(name="case43_MA_diag.json"):
    d = json.load(open(os.path.join(RES, name), encoding="utf-8"))
    phi = np.array(d["phi_field"])
    cir = np.array(d["circles"])
    h = d["h"]
    nx, ny = int(round(W / h)), int(round(H / h))
    xs = np.linspace(0, W, nx + 1)
    ys = np.linspace(0, H, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    co = np.column_stack([X.ravel(), Y.ravel()])
    phi = phi[:co.shape[0]]
    # 到最近圆心距离 → 界面距
    dist = np.full(co.shape[0], 1e9)
    rim = np.zeros(co.shape[0], dtype=bool)
    for (xc, yc) in cir:
        r = np.hypot(co[:, 0] - xc, co[:, 1] - yc)
        dist = np.minimum(dist, np.abs(r - RF))
        rim |= r < RF
    dam = phi > 0.2
    print(f"nodes={co.shape[0]}  damaged(phi>0.2)={dam.sum()} ({100 * dam.mean():.1f}%)")
    if dam.sum():
        dd = dist[dam]
        print(f"  damaged nodes: distance to nearest interface (mm): "
              f"min={dd.min():.4f} median={np.median(dd):.4f} max={dd.max():.4f}")
        print(f"  share within h={h}: {100 * np.mean(dd <= h):.1f}%")
        print(f"  share inside fibre: {100 * np.mean(rim[dam]):.1f}%")
        yy = co[dam, 1]
        xx = co[dam, 0]
        print(f"  damaged x range {xx.min():.3f}-{xx.max():.3f}, "
              f"y range {yy.min():.3f}-{yy.max():.3f}; "
              f"in crack-line band |y-0.1|<0.01: {100 * np.mean(np.abs(yy - 0.1) < 0.01):.1f}%")
    nd = phi > 0.02
    print(f"  phi>0.02: {nd.sum()} ({100 * nd.mean():.1f}%), "
          f"median dist={np.median(dist[nd]) if nd.sum() else float('nan'):.4f}")


if __name__ == "__main__":
    main()
