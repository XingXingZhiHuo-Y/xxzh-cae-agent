# -*- coding: utf-8 -*-
"""fig_report.py —— 报告用图：几何/网格示意 + 单元级验证三联图

输出（results/）：
  fig_geom43.png   —— 算例 4.3 微尺度单边缺口板：几何 + 纤维分布 + 网格局部放大
  fig_verify.png   —— V2（扩散 vs erfc，自研 vs Abaqus DC2D4）+ V3a（单轴相场 vs 解析峰值）
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

W, H, A0, RF = 0.1, 0.2, 0.05, 0.005


def fig_geom():
    d = json.load(open(os.path.join(RES, "case43_NM_h05.json")))
    cir = np.array(d["circles"])
    h = d["h"]
    fig = plt.figure(figsize=(11, 4.2))

    ax = fig.add_subplot(1, 2, 1)
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, lw=1.2, ec="k"))
    ax.plot([0, A0], [H / 2, H / 2], "k-", lw=2.0)
    for x, y in cir:
        ax.add_patch(plt.Circle((x, y), RF, fill=True, fc="0.75", ec="0.35", lw=0.5))
    for xx in np.linspace(0, W, 11):
        ax.plot([xx, xx], [0, H], color="0.85", lw=0.3, zorder=0)
    for yy in np.linspace(0, H, 21):
        ax.plot([0, W], [yy, yy], color="0.85", lw=0.3, zorder=0)
    ax.annotate("initial crack $a_0=W/2$", xy=(A0 * 0.55, H / 2), xytext=(0.004, H * 0.60),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("$u_y$ (top edge)", xy=(W / 2, H), xytext=(W * 0.42, H * 1.03),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlim(-0.005, W * 1.05)
    ax.set_ylim(-0.008, H * 1.06)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("case 4.3 geometry: W=%.1f, H=%.1f mm, %d fibres d=%.2f mm"
                 % (W, H, len(cir), 2 * RF), fontsize=9)

    ax2 = fig.add_subplot(1, 2, 2)
    zoom_w, zoom_h = 0.03, 0.03
    x0, y0 = 0.03, 0.085
    for xx in np.arange(x0, x0 + zoom_w + 1e-12, h):
        ax2.plot([xx, xx], [y0, y0 + zoom_h], color="0.4", lw=0.4)
    for yy in np.arange(y0, y0 + zoom_h + 1e-12, h):
        ax2.plot([x0, x0 + zoom_w], [yy, yy], color="0.4", lw=0.4)
    for x, y in cir:
        if x0 - RF < x < x0 + zoom_w + RF and y0 - RF < y < y0 + zoom_h + RF:
            ax2.add_patch(plt.Circle((x, y), RF, fill=True, fc="0.7", ec="k", lw=0.6))
    ax2.set_xlim(x0, x0 + zoom_w)
    ax2.set_ylim(y0, y0 + zoom_h)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("mesh zoom: Q4, h = %.4f mm, %d elements total"
                  % (h, d["nelem"]), fontsize=9)
    fig.tight_layout()
    p = os.path.join(RES, "fig_geom43.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


def fig_verify():
    d2 = json.load(open(os.path.join(RES, "verify_v2b_abaqus.json")))
    d2o = json.load(open(os.path.join(RES, "verify_v2.json")))
    d3 = json.load(open(os.path.join(RES, "verify_v3a.json")))["V3a"]

    fig = plt.figure(figsize=(11, 4.2))
    ax = fig.add_subplot(1, 2, 1)
    s = np.array(d2["sample"])
    D, t, CS = d2["D"], d2["t"], 7.45
    xs = np.linspace(0, d2["L"], 400)
    from math import erfc, sqrt
    ax.plot(xs, [CS * erfc(x / (2 * sqrt(D * t))) for x in xs], "k-", lw=1.6,
            label="erfc analytic")
    ax.plot(s[:, 0], s[:, 1], "o", ms=4, mfc="none", label="Abaqus DC2D4")
    ax.plot(s[:, 0], s[:, 2], "x", ms=5, label="in-house Q4 (pfcore)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("C (%)")
    ax.set_title("V2: 1D diffusion, t=%.0f s, D=%.2e mm$^2$/s\nmax rel. error "
                 "Abaqus %.3f%%, in-house %.2f%%"
                 % (t, D, 100 * d2["max_rel_err"],
                    100 * d2o["V2"]["max_rel_err"]), fontsize=9)
    ax.set_xlim(0, 0.5)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(1, 2, 2)
    cv = np.array(d3["curve"])
    ax.plot(cv[:, 0], cv[:, 1], "-", lw=1.6, label="phase-field FE")
    ax.axhline(d3["sigma_c_analytic"], color="r", ls="--", lw=1.2,
               label="AT2 1D analytic $\\sigma_c$=%.1f MPa" % d3["sigma_c_analytic"])
    ax.set_xlabel("strain (%)")
    ax.set_ylabel("$\\sigma$ (MPa)")
    ax.set_title("V3a: homogeneous uniaxial tension, $\\ell$=%.3f mm\npeak deviation %.2f%%"
                 % (d3["l"], 100 * d3["rel_err"]), fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(RES, "fig_verify.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


fig_geom()
fig_verify()
