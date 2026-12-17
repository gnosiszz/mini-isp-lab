# V4 对照实验与噪声自适应原型 V4.1

[数据表](tables.md) · [逐相位 CSV](results.csv) · [索尼同心圆](rings.html) · [索尼西门子星](star.html) · [400% 拼图](sony.png)

## 调研与取舍

- [darktable 的去马赛克说明](https://docs.darktable.org/usermanual/5.8/en/module-reference/processing-modules/demosaic/) 与 [RawTherapee 的算法选择](https://rawpedia.pixls.us/demosaicing/) 都区分平坦区和高频区，并介绍局部双算法融合。V4 已同时算多种候选。这次沿用 V4 的纹理估计，只在可信的低信噪比区域修正缺失通道。
- [RCD 作者仓库](https://github.com/LuisSR/RCD-Demosaicing) 关注过冲与颜色校正误差。后续应增加小亮点周围的过冲测试。星空图有劣势，目前还不能把原因归结为过冲。
- [Zhang 与 Wu 的方向 LMMSE](https://pubmed.ncbi.nlm.nih.gov/16370469/) 用横纵色差的统计估计恢复绿色。这里借鉴局部方差决定修正程度的思路，没有复刻论文的方向估计器。
- [Adobe Raw Details](https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop-photos/enhance-details.html) 提供 Bayer 和 X-Trans 细节增强。没有获得可同条件比较的 Adobe 线性输出。AMaZE、RCD、LMMSE、VNG4 和 Adobe 仅作参考，未纳入排名。LibRaw VNG 与 VNG4 要区分。

## 方法与复现

用项目虚拟环境在仓库根目录运行。对照脚本使用 tests 目录的 DNG 夹具，需要项目开发依赖。

    $env:OMP_NUM_THREADS="4"
    .\.venv\Scripts\python.exe study_v41.py
    .\.venv\Scripts\python.exe sony_v41.py
    .\.venv\Scripts\python.exe docs/v41/tables.py
    .\.venv\Scripts\python.exe -m pytest tests/test_v41.py tests/test_bayer_gate.py

    from mini_isp.v41 import v41
    rgb = v41(raw, "RGGB")

输入归一化线性 Bayer。用同色四点混合差分的绝对值中位数估算噪声。至少 10% 的 16×16 区块方差要足够低，并检查同色空间相关性及两组绿色的相关性。若证据不足或估计值低于 0.002，自动回退到 V4。建议分块处理时先对全幅计算 noise_floor，再将同一个 sigma 显式传给每块，防止裁切改变估计。显式 sigma=0 可关闭修正。

用 5×5 实测同色均值作为保守候选，从局部方差中扣除预计噪声贡献。纹理越明显，候选权重越低，最终最多修正 45%，原始 CFA 采样保持不变。full_gain 是通过线性外推恢复的满强度消融值，不计作独立算法，不报告耗时。算法假设白噪声，不是针对相机标定的信号相关噪声模型。

## 公平性和局限

- 固定随机种子 143。256×256 线性 RGB 重采样，四种 CFA。额外噪声为归一化 RAW 域高斯标准差。截断输入至 [0,1] 后用 15871 个有效间隔量化。LibRaw 0.22.2 / rawpy 0.28.0 读取同一份数值生成的 DNG，单位白平衡、线性、无相机矩阵、无自动提亮。每次校验实测点。LR-AHD 为库实现，ahd 是项目教学版。
- 各边裁去 12 px，PSNR 峰值 1，先算每幅再等权平均。chroma 为 R−G、B−G 相对于真值的联合 RMSE。LibRaw 受无符号整数限制，另列同样裁切输出至 [0,1] 后的 clipped_psnr。计时是单次观察，LibRaw 包括内存 DNG 打开和后处理，V4.1 为 V4 加估噪与修正，运行期间存在其他任务。不可用于严谨的速度排名。
- V3 权重训练已使用织物、彩色边缘和斜边的同类生成器。灰度图有复制单通道的捷径。五张彩色图已有开发历史。new_ 三组裁切在调低融合强度前看过满强度结果，不能当作最终盲测。五张彩图的均值不要外推至所有相机。
- 索尼 DSC05852 的两个 256 px 裁切统一黑白电平、白平衡，预留三倍高光空间后重新量化供双方输入，使用一致的 CCM 和显示曲线。没有配对 RGB 真值。拼图为中心 80 px 最近邻放大，交互页可查看 V4.1。裁切估噪与整幅可能不同。

## 解读

五张未额外加噪的彩图平均 PSNR 为 39.92 dB，V4 与 V4.1 一致。V4 在摩托车与显微图领先，星空低于 LR-VNG 约 1.33 dB。对五张图加 σ=0.01 噪声，V4.1 的 PSNR 提升 0.27 dB，但色差 RMSE 从 0.01507 升到 0.01522。满强度提高 0.44 dB，色差 RMSE 升至 0.01567。30 个条件中 10 个平均 PSNR 改善，20 个持平。保留 V4 作为伪色优先的默认参考。

索尼标靶在这两块区域上的 8 位显示 RGB 最大减最小通道差均值，按拼图从左至右分别为同心圆 0.50、8.56、9.07、11.96，西门子星 0.36、7.96、8.91、15.74。这是近灰度区域的残余颜色指标，不能区分错误去色与正确的中性恢复。

所有 256×256 输入计时中位数为 V4 300 ms，V4.1 305.5 ms，LR-AHD 8.3 ms。V4 的多候选重建是重要的工程瓶颈。
