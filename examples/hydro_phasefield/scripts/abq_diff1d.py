# -*- coding: utf-8 -*-
"""abq_diff1d.py —— 用 Abaqus 自带 mass diffusion 独立复核一维扩散（V2 的交叉验证）

目的：自研内核 pfcore.py 的扩散求解与 Abaqus DC2D4 单元 + *MASS DIFFUSION 分析步
解同一个一维问题，两者都与 erfc 解析解比。这一步只验「能不能算准扩散」，
不涉及相场（Abaqus 无 φ 自由度，见报告第 3 章）。

模型：0 < x < 0.1 mm 的窄条（y 向 1 层单元，平面），DC2D4 单元
      初始 C = 0，左端 x=0 固定 C = 7.45%（DOF 11），右端自由（对称/无通量）
      D = 1.45e-6 mm^2/s，t = 30000 s
解析：半无限体 C(x,t) = Cs * erfc(x / (2*sqrt(D*t)))，右端 x=0.1 处 C≈0 满足半无限假设

运行：abq_run_script(这个文件, work_dir="works/.../raw")
"""
import json
import os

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
if not os.path.isdir(HERE):
    HERE = os.getcwd()                    # = raw/
os.chdir(HERE)                            # Abaqus 作业文件落在 cwd
INP = os.path.join(HERE, "diff1d.inp")


def write_inp():
    with open(INP, "w") as f:
        f.write("*HEADING\n1D mass diffusion cross-check (Abaqus DC2D4)\n")
        f.write("*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO, CONTACT=NO\n")
        f.write("*NODE, NSET=NALL\n")
        n = 1
        for i in range(NX + 1):
            x = LX * i / NX
            for j in range(2):
                f.write("%d, %.10f, %.10f\n" % (n, x, 0.001 * j))
                n += 1
        f.write("*ELEMENT, TYPE=DC2D4, ELSET=EALL\n")
        for i in range(NX):
            a = 2 * i + 1
            f.write("%d, %d, %d, %d, %d\n" % (i + 1, a, a + 2, a + 3, a + 1))
        left = ""
        f.write("*NSET, NSET=NLEFT\n1, 3\n")
        f.write("*NSET, NSET=NRIGHT\n%d, %d\n" % (2 * NX + 1, 2 * NX + 2))
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=EPOXY\n")
        f.write("*MATERIAL, NAME=EPOXY\n")
        f.write("*DIFFUSIVITY\n%.6e, ,\n" % D)
        f.write("*SOLUBILITY\n1.0, ,\n")
        f.write("*INITIAL CONDITIONS, TYPE=CONCENTRATION\nNALL, 0.0\n")
        f.write("*STEP, NAME=DIFF, INC=600\n")
        f.write("*MASS DIFFUSION\n")
        f.write("50.0, %.3f, 50.0, 50.0\n" % T_END)
        f.write("*BOUNDARY\nNLEFT, 11, 11, %.3f\nNRIGHT, 11, 11, 0.0\n" % CS)
        f.write("*OUTPUT, FIELD, FREQUENCY=1\n")
        f.write("*ELEMENT OUTPUT, ELSET=EALL\nCONC\n")
        f.write("*END STEP\n")


def submit():
    from abaqus import mdb
    from abaqusConstants import ANALYSIS, OFF
    j = mdb.JobFromInputFile(name="diff1d", inputFileName=os.path.abspath(INP),
                             type=ANALYSIS, numCpus=1, numDomains=1)
    j.submit(consistencyChecking=OFF)
    j.waitForCompletion()
    return j.status


def read_odb():
    """返回 (xc, c)：单元积分点 CONC 按单元平均，横坐标取单元中心"""
    odb = openOdb(os.path.join(HERE, "diff1d.odb"), readOnly=True)
    step = odb.steps[list(odb.steps.keys())[-1]]
    nf = len(step.frames)
    print("n frames:", nf)
    fr = step.frames[nf - 1]
    print("frame t:", fr.frameValue, "fields:", list(fr.fieldOutputs.keys()))
    if "CONC" in list(fr.fieldOutputs.keys()):
        fo = fr.fieldOutputs["CONC"]
        acc = {}
        for v in fo.values:
            acc.setdefault(v.elementLabel, []).append(float(v.data))
        odb.close()
        pairs = sorted((k, sum(q) / len(q)) for k, q in acc.items())
        xc = np.array([LX * (k - 0.5) / NX for k, _ in pairs])
        c = np.array([q for _, q in pairs])
        return xc, c
    odb.close()
    raise RuntimeError("no CONC field in odb")


def main():
    write_inp()
    st = submit()
    print("job status:", st)
    x, c = read_odb()
    from math import erfc, sqrt
    ana = np.array([CS * erfc(xx / (2.0 * sqrt(D * T_END))) for xx in x])
    err = np.abs(c - ana) / CS
    i0 = 0
    res = dict(t=T_END, D=D, nx=NX, nelem=int(len(c)),
               max_rel_err=float(err.max()), mean_rel_err=float(err.mean()),
               C_left=float(c[i0]), C_right=float(c[-1]),
               analytic_right=float(ana[-1]),
               sample=[[float(x[i]), float(c[i]), float(ana[i])]
                       for i in range(0, len(x), max(1, len(x) // 10))])
    out = os.path.join(RES, "verify_v2b_abaqus.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("max_rel_err = %.4f%%  mean = %.4f%%" % (100 * err.max(), 100 * err.mean()))
    print("C at x~0 = %.4f (bc %.2f)  C at x~0.1 = %.4f (analytic %.4f)"
          % (c[0], CS, c[-1], ana[-1]))
    print("written", out)


main()
