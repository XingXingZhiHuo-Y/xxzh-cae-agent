# 复现案例：复合材料吸湿环境相场断裂（hydro_phasefield）

> 对应架构技术报告 §9.3 的端到端案例：**任务最核心的工具（三场耦合有限元内核）在任务开始时尚不存在**，由智能体在任务内现场合成并验证。
> 本目录公开该案例的**自研代码、验证数据与报告**，供复核与复跑；被复现论文原文不包含在内。

## 目录内容

```
scripts/
  pfcore.py            自研 u–φ–C 三场 staggered 有限元内核（2D 平面应变 Q4）
  case41.py … case45.py 论文算例 4.1–4.5 驱动脚本
  chk_*.py             单元级验证（自由膨胀 / 一维扩散 / AT2 峰值应力）
  verify_elem.py       单元级三门槛 + SENT 一键验证
  diag43.py, inv_gc.py, lefm.py   算例 4.3 未达标的归因与参数辨识
  fig_report.py, cmp_final.py     报告图表与对比汇总
  abq_diff1d*.py       Abaqus 独立校核（一维扩散，需 Abaqus 环境，可选）
  theory.md            作者自己的理论推导（对应论文 Eq.1–33）
raw/
  diff1d.inp, diff1d2.inp   Abaqus 校核输入（自产）
results/
  final_table.csv      五算例复现结果与偏差汇总
  verify_v1/v2/v3a/v3b.json  单元级门槛验证数据
  fig41_contours.png, fig45_case45_dlow_fields.png  代表图
  报告_复合材料吸湿环境相场断裂复现.docx  完整报告（已脱敏）
```

## 运行

依赖：`numpy`、`scipy`（`pip install numpy scipy`）。

```bash
cd scripts
python case41.py            # 算例 4.1；其余 case42–45 同理
python chk_mat.py           # 单元级验证
```

脚本默认把结果写到运行目录（可用 `--out` 指定）；与论文对比的汇总见 `results/final_table.csv`，
单元级门槛见 `results/verify_*.json`。

**Abaqus 独立校核（可选）**：在 Abaqus Python 环境中运行 `scripts/abq_diff1d*.py`
（先 `cd` 到 `raw/`，或让脚本按相对路径定位）；它会提交/读取 `diff1d.inp` 做一维扩散复算，
与自研内核、erfc 解析解三方对比。无 Abaqus 不影响主复现。

## 结果摘要

- 单元级门槛：自由膨胀 0.000%、一维扩散 0.275%（erfc）/0.9%（Abaqus）、AT2 峰值 0.01% —— 全部通过；
- 五算例：4 个通过 ≤10% 判据；算例 4.3（NM）峰值偏差 −43%~−46% **未通过**，
  已归因为论文未给出的界面断裂参数与纤维布局（见 `diag43.py` / `inv_gc.py` 与报告）。

## 真机验证（2026-12-03，三次独立运行）

在本公开子集上真实运行（Python 3.14.6 / numpy 2.5.4 / scipy 1.18.1）：
算例 4.1 以 `--h 0.0005 --l 0.0005` **三次独立运行均通过** ≤10% 判据（峰值 5.1633 N vs 论文 5.35 N，−3.49%），
单元级四门槛（自由膨胀 / erfc 扩散 / AT2 峰值 / SENT）全部通过。
详见 [`VERIFICATION.md`](VERIFICATION.md)（含命令、数据表与图）：

![三次运行 vs 论文](results/verify_fig_case41.png)

## 未包含（有意排除）

- 被复现论文 **原文 PDF 与原文摘录**（版权原因；引用见下）；
- 大体积场数据（`case43_*.json`、`.npz`）、求解器二进制（`.odb`）与调试脚本；
- 任务状态文件与内部路径。如需完整数据，请联系作者。

## 引用

- Au-Yeung K., Quintanas-Corominas A., Martínez-Pañeda E., Tan W.
  *Hygroscopic Phase Field Fracture Modelling of Composite Materials.*（复现对象）
- 新星之火 V0.3 架构技术报告 §9.3：[`../../docs/architecture.md`](../../docs/architecture.md)

## 许可

- **代码与自产验证数据/图表**：MIT，见 [`LICENSE`](LICENSE)。
- **报告文档**：© 作者，遵循仓库 [`PAPER-LICENSE`](../../PAPER-LICENSE)（CC BY-NC-ND）。
- 被复现论文原文不在本目录，不受上述许可授权。