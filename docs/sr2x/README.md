# SR2×｜单帧 Bayer 二倍重建

[研发交接](../V4_HANDOFF.md) · [推理](../../mini_isp/sr2x.py) · [训练](../../train_sr2x.py) · [评测](../../evaluate_sr2x.py) · [训练元数据](../../models/sr2x_natural.json)

输入 H×W Bayer，输出 2H×2W RGB。默认权重为 `models/sr2x_natural.pt`。`sr2x_smoke.pt` 仅作流程验证。V5 是另一条原尺寸去马赛克路线，不能替换这里的模型。

## 现有评测

[480 行逐条件数据](results.csv) · [协议、权重哈希和汇总](summary.json)

| 条件 | SR PSNR | V4.2 后双三次插值 | 差值 |
|---|---:|---:|---:|
| 无额外噪声 | 34.18 | 33.67 | +0.51 dB |
| 加噪，已知噪声 | 33.63 | 33.27 | +0.36 dB |
| 加噪，自动估计 | 33.49 | 33.25 | +0.24 dB |
| 模糊后采样 | 33.17 | 32.12 | +1.05 dB |

留出图为 retina、hubble_deep_field、camera、brick、grass。采用 384×384 高分辨率中心裁切，面积平均后取 CFA，评分去掉高分辨率边缘 8 px。模糊组在面积采样前施加 σ=0.9 的高斯模糊。真值来自逆 sRGB 图，无法据此证明真实相机分辨率翻倍。

索尼 α7C II 样片只验证接口及一致性，输入 384×384，输出 768×768，最大 CFA 误差约 0.00637。含噪模式的投影允许偏差。请区分 SR、SR-hard、SR-auto 三种结果。

## 检查

从项目根目录运行，使用含 PyTorch 的项目虚拟环境。

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_sr2x.py
& .\.venv\Scripts\python.exe -c "from mini_isp.sr2x import checkpoint_info; print(checkpoint_info())"
```

复跑训练或评估前先核对模型和报告输出路径，避免替换当前权重与基准。
