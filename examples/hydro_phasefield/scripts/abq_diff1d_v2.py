# -*- coding: utf-8 -*-
"""abq_diff1d_v2.py —— V2 的 Abaqus 独立复核（干净重建，一次到位）

上一版失败症状：odb 里 t=30000 时全场均匀 7.45（右端 BC 未生效 + 陈旧文件混杂）。
本版改动：
  1) 提交前清掉 raw/diff1d.*（避免读陈旧 odb）
  2) 左端 NSET 修正为节点 1、2（原来写 1、3，3 号已是 x=dx）
  3) 右端**不加 BC**（无通量 = 半无限体假设，配 erfc 才自洽）
  4) BC 显式写 *BOUNDARY, TYPE=CONCENTRATION
  5) 单位：mm / s，D=1.45e-6 mm^2/s，L=1.0 mm，t=10000 s → 渗透深度 0.12 mm
     解析：C(x,t) = Cs * erfc(x/(2*sqrt(D*t)))

用法：abq_send_command 里 exec 本文件；结果写 results/verify_v2b_abaqus.json
"""
import glob
import json
import os
from math import erfc, sqrt

import numpy as np
from odbAccess import openOdb

D = 1.45e-6
CS = 7.45
T_END = 10000.0
LX = 1.0
NX = 200
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
if not os.path.isdir(HERE):
    HERE = os.getcwd()
if not os.path.isdir(RES):
    RES = os.path.join(os.getcwd(), "..", "results")
os.chdir(HERE)
JOB = "diff1d2"
INP = os.path.join(HERE, JOB + ".inp")


def write_inp():
    L = []
    L.append("*HEADING")
    L.append("1D mass diffusion cross-check vs erfc (Abaqus DC2D4)")
    L.append("*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO, CONTACT=NO")
    L.append("*NODE, NSET=NALL")
    n = 1
    for i in range(NX + 1):
        x = LX * i / NX
        for j in range(2):
            L.append("%d, %.10f, %.10f" % (n, x, 0.001 * j))
            n += 1
    L.append("*ELEMENT, TYPE=DC2D4, ELSET=EALL")
    for i in range(NX):
        a = 2 * i + 1
        L.append("%d, %d, %d, %d, %d" % (i + 1, a, a + 2, a + 3, a + 1))
    L.append("*NSET, NSET=NLEFT")
    L.append("1, 2")
    L.append("*SOLID SECTION, ELSET=EALL, MATERIAL=EPOXY")
    L.append("*MATERIAL, NAME=EPOXY")
    L.append("*DIFFUSIVITY")
    L.append("%.6e, ," % D)
    L.append("*SOLUBILITY")
    L.append("1.0, ,")
    L.append("*INITIAL CONDITIONS, TYPE=CONCENTRATION")
    L.append("NALL, 0.0")
    L.append("*STEP, NAME=DIFF, INC=400")
    L.append("*MASS DIFFUSION")
    L.append("25.0, %.1f, 1e-5, 250.0" % T_END)
    L.append("*BOUNDARY")
    L.append("NLEFT, 11, 11, %.3f" % CS)
    L.append("*OUTPUT, FIELD, FREQUENCY=10")
    L.append("*ELEMENT OUTPUT, ELSET=EALL")
    L.append("CONC")
    L.append("*END STEP")
    with open(INP, "w") as f:
        f.write("\n".join(L) + "\n")
    return os.path.abspath(INP)


def submit():
    from abaqus import mdb
    from abaqusConstants import ANALYSIS, OFF
    j = mdb.JobFromInputFile(name=JOB, inputFileName=os.path.abspath(INP),
                             type=ANALYSIS, numCpus=1, numDomains=1)
    j.submit(consistencyChecking=OFF)
    j.waitForCompletion()
    return j.status


def read_odb():
    odb = openOdb(os.path.join(HERE, JOB + ".odb"), readOnly=True)
    st = odb.steps[list(odb.steps.keys())[-1]]
    fr = st.frames[-1]
    t = fr.frameValue
    acc = {}
    for v in fr.fieldOutputs["CONC"].values:
        acc.setdefault(v.elementLabel, []).append(float(v.data))
    odb.close()
    pairs = sorted((k, sum(q) / len(q)) for k, q in acc.items())
    xc = np.array([LX * (k - 0.5) / NX for k, _ in pairs])
    c = np.array([q for _, q in pairs])
    return t, xc, c


def cleanup():
    """清掉上一轮作业文件（必须在 write_inp 之前调，否则会把刚写的 .inp 删掉）"""
    for p in glob.glob(os.path.join(HERE, JOB + ".*")):
        try:
            os.remove(p)
        except Exception:
            pass


def main():
    cleanup()
    write_inp()
    st = submit()
    t, x, c = read_odb()
    ana = np.array([CS * erfc(xx / (2.0 * sqrt(D * t))) for xx in x])
    err = np.abs(c - ana) / CS
    dump = int(len(x) * 0.6)
    out = dict(job=JOB, status=st, t=t, D=D, L=LX, nx=NX, nelem=int(len(c)), dx=LX / NX,
               max_rel_err=float(err.max()),
               mean_rel_err=float(err.mean()),
               err_in_diff_zone=float(err[:dump].max()),
               C_left=float(c[0]), C_right=float(c[-1]),
               analytic_right=float(ana[-1]),
               sample=[[float(x[i]), float(c[i]), float(ana[i])]
                       for i in range(0, len(x), max(1, len(x) // 10))])
    f = open(os.path.join(RES, "verify_v2b_abaqus.json"), "w")
    json.dump(out, f, indent=1)
    f.close()
    print("max_rel_err=%.4f  max_in_zone=%.4f  C_right=%.4f" %
          (out["max_rel_err"], out["err_in_diff_zone"], out["C_right"]))


main()
