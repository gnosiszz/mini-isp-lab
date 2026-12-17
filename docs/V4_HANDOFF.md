# Mini-ISP Lab｜Bayer 去马赛克研发交接

2026-12-17 · [项目首页](../README.md) · [V4.2 主报告](v42/README.md) · [分场景数据](v42/tables.md) · [索尼 400% 对照](v42/sony_400pct.png)

**从 V4.2 继续。** V4 保留为伪色优先基线，V4.1 保留为噪声修正对照。V4.2 已完成联合色差约束、点源诊断和浮点参考对比。V4.3 的局部方差门控未通过验证，不是可用版本。V5 和 SR2× 分开评估。

## 可直接交给下一位 AI

> 阅读本文和链接报告，先跑基线测试，再在独立模块中改进 V4.2。第一轮针对散粒噪声、读出噪声和白平衡增益下的色差回退，比较自动估噪、已知噪声和局部预测残差。另做星点亮核和色环专项。保留四 CFA 相位、逐图失败案例、消融和 400% 同位置比较。不要重复 V4.3 已否决的单变量扫描。不要覆盖基线、现有权重、实验报告或其他任务的未提交改动。OLPF 和 CCD 由其他任务负责。未经用户要求不推送。

请从 [GitHub 仓库](https://github.com/gnosiszz/mini-isp-lab) 获取最新 main 分支，在仓库根目录检查 Git 状态。下文的 Windows 路径是原工作区示例，其他机器请替换为实际路径。[V4.2 实验压缩包](v42-experiment-bundle.zip) 只包含该轮增量，不能独立运行，也不含 V4.3、V5 或 SR2×。

## 1. 代码与实验路线

| 进度 | 入口 | 交接重点 |
|---|---|---|
| V1–V2 | [局部残差](../mini_isp/adaptive.py) · [文字研究](text-study/README.md) | AHD 消融、字号与相位。灰度复制可在无彩色场景获得虚高成绩 |
| V3 | [候选融合](../mini_isp/raw_gate.py) · [权重](../mini_isp/raw_gate.json) · [扫频](raw-gate/README.md) | 16→24→6 网络。权重是重建偏好，不是颜色真伪概率 |
| V4 | [Bayer 结构优化](../mini_isp/bayer_gate.py) · [消融](bayer-study/README.md) | 载波解调、双色笔画、绿色引导。`diagnostics=True` 返回 RGB 和三张修正权重图 |
| V4.1 | [噪声估计](../mini_isp/v41.py) · [LibRaw 对照](v41/README.md) | 同色均值修正提高 PSNR，实测点与缺失通道噪声相关性下降，色差可能变差 |
| **V4.2** | [联合求解](../mini_isp/v42.py) · [开发扫描](v42-development/probe.csv) · [实测](v42/README.md) | 锁定 CFA 实测通道，对两个缺失通道求解 RGB 与色差联合二次目标 |
| 点源 | [诊断及消融](v42-points/README.md) · [失败图](v42-points/failures.png) | 方向回退损伤斜边和织物，未集成 |
| 独立参考 | [构建说明](v42-reference/README.md) · [版本参数](v42-reference/backend.json) | librtprocess 的 RCD、AMaZE 已实测。独立程序，非 rawpy 默认显影 |
| V4.3 探索 | [负结果](v43-development/README.md) · [脚本](../study_v43.py) | 1008 行高斯噪声实验，未验证散粒噪声。保留结果，不作为发布版 |
| V5 研究 | [模型接口](../mini_isp/neural_v5.py) · [训练脚本](../train_v5.py) | 交接时未找到默认 `models/v5_natural.pt`。不宣称训练已完成 |
| SR2× | [独立报告](sr2x/README.md) · [推理](../mini_isp/sr2x.py) | 已有自然图权重与 480 行结果。输出尺寸加倍，不能与原尺寸算法直接排名 |

## 2. 先复现，再修改

从项目根目录运行 PowerShell。优先使用已有 Python 3.13 虚拟环境。新环境参考 requirements-dev.txt，确认 pandas、rawpy、tifffile 可用。SR2× 和 V5 另需 PyTorch。V4 系列无需重新训练。

```
Set-Location D:\aipicture\mini-isp-lab
git status -sb
$py = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "4"
& $py -m pytest -q tests/test_bayer_gate.py tests/test_v41.py tests/test_v42.py tests/test_v42_math.py
& $py -m pytest -q tests/test_sr2x.py
& $py -c "from mini_isp.samples import sample_frame; from mini_isp.v42 import v42; print(sample_frame().data.shape)"
```

```python
from mini_isp.v42 import v42
auto = v42(raw, pattern)
baseline = v42(raw, pattern, sigma=0)
known = v42(raw, pattern, sigma=0.01)
conservative = v42(raw, pattern, strength=0.75)
```

- 接口使用二维归一化线性 Bayer，支持四种 CFA。输出 H×W×3 float32，保留实测值及负值、超白值，禁止原地改写输入。显影在重建之后进行。
- 分块前整图估噪，同一幅图使用同一份 sigma。四元噪声、黑白电平和增益需随奇数裁切起点调整。80 px halo 已通过现有测试，尚未证明最小。
- [主实验](../study_v42.py)、[旧基准配对](../study_v42_legacy.py)、[汇总](../summarize_v42.py)、[索尼实拍](../sony_v42.py) 有固定输出路径。复跑前先分离新输出，避免覆盖历史。对照 [基线哈希](v42/baseline_hashes.json) 确认代码和权重。
- 实拍用 [DSC05852 样片入口](../mini_isp/samples.py)，索尼 α7C II，ISO 200、50 mm、F2、1/50 s，RGGB 1792×1184。机内成片只作参考，不当作真值。

## 3. 当前结果

历史五图同输入的加噪 PSNR / 色差 RMSE 从 V4 的 36.60395 / 0.015072，经 V4.1 的 36.87181 / 0.015217，到 V4.2 的 **36.88424 / 0.014972**。原定首轮双指标目标已达到。下面使用独立列出的三种子协议，不能把数值与历史单轮混算。

| 场景 | V4.2 自动 | AMaZE | 解读 |
|---|---:|---:|---|
| 五图无额外噪声 | 39.92373 / 0.013258 | 40.55571 / 0.012698 | AMaZE 两项领先 |
| 五图高斯噪声 | 36.86601 / 0.014972 | 36.73195 / 0.014992 | V4.2 均值小幅领先 |
| 三张留出裁切，高斯噪声 | 37.79878 / 0.013167 | 37.61966 / 0.013152 | V4.2 PSNR 较高，色差略差 |
| 五图散粒、读出和白平衡 | 36.31120 / 0.015604 | 36.50022 / 0.015786 | V4.2 色差较低，PSNR 落后 |

[主实验汇总](v42/summary.csv) · [参考后端汇总](v42/references_summary.csv) · [最差色差](v42/worst_chroma.csv) · [最差 PSNR](v42/worst_psnr.csv)

256×256 线性 RGB，四 CFA，种子 143、271、911，15871 个有效量化间隔，裁边 12 px。PSNR 峰值 1，色差 RMSE 由 R−G、B−G 相对于真值的误差计算。先逐条件评分再等权平均。已有裁切现已用于研发，后续需要新增未调参场景。

## 4. 下一轮实验优先级

1. **估噪和色差回退。** 重点看 [彩色织物](v42/colored_fabric_400pct.png)、暗部和星空。先归因比较自动、已知噪声与关闭修正。再用跨扰动稳定性或留一预测误差决定是否修正。留一预测要排除当前位置的原始观测，不能对已恢复的实测值直接取零残差。V4.3 已试过用 9×9 色差方差扫描五档阈值，未同时改善两个目标。
2. **星点亮核。** Hubble 对 LR-VNG 的总 MSE 差距有 79.7% 来自亮核，主要差距在 V3 已出现。加噪点源中 V4.2 相对 V4 通量 MAE 从 22.43% 降至 21.42%，但外环相对色差从 1.71% 升至 2.44%，漏检从 4 增至 9。先检验候选融合在亮核和外环的行为，分报通量、峰值、质心、色环、漏检和斜边回归。不要直接启用此前失败的方向回退。
3. **性能与独立验证。** 独立模块验证后再考虑 UI。固定设备、线程和输入，分别量化候选重建耗时、峰值内存、预热后中位数与 P95。RCD/AMaZE 已有 [多种子配对脚本](../study_v42_ref_compare.py)，复用它并保留第三方许可和版本信息。

## 5. 验收

保留 V4、V4.1、V4.2 同输入对照，至少三种子、四相位、多个噪声条件。封存新验证集后再决定阈值。分别给出平均值、最差场景和单项退化，避免用整体去色或平滑提高分数。提交给用户的结果包含源码、复现命令、逐条件 CSV、失败案例、400% 对比和专项测试。若创建或修改 Git 提交，遵循 AGENTS.md 的尾注要求。
