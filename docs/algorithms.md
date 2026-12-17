# Debayer 算法调研与本项目实现

检索日期：2026-11-15。这里按重建思路整理；没有一个算法能在所有纹理、噪声和传感器上都最好。表中的复杂度是方法结构的定性说明，不是本机测量结论。

| 方法 | 核心思路 | 观察重点 | 本项目状态 |
|---|---|---|---|
| Bilinear | 分别插值 R/G/B，使用最近同色采样点 | 高频细节模糊、斜边拉链、伪色 | 独立 NumPy/SciPy 实现 |
| Malvar–He–Cutler, 2004 | 固定 5×5 滤波器，在双线性估计上加入跨通道二阶梯度修正 | 速度与清晰度、锐利边缘过冲 | 按论文系数独立实现 |
| Hamilton–Adams | 一阶差分与二阶差分决定水平/垂直绿色插值，再插值色差 | 边缘方向判断、方向误判造成的纹理伪色 | 方向绿色 + 双线性色差的教学实现 |
| AHD, 2005 | 构造 H/V 候选；在感知空间比较局部同质性；抑制色差伪影 | 斜边、细线、方向选择、计算代价 | 教学复现，详见下文 |
| VNG / VNG4 | 按局部梯度选择多个插值方向 | 平坦区和噪声、细节锐度 | 接入 OpenCV VNG（8 位估计）；不是 VNG4 |
| OpenCV Edge-Aware | 依梯度选择绿色插值方向 | 快速方向插值、细线与边缘 | OpenCV EA（16 位估计） |
| PPG | 分组估计像素颜色，使用边缘信息 | 速度、方向伪影 | [LibRaw 独立实测](v41/README.md) |
| DCB | 迭代校正颜色与方向估计 | 细纹、色差修正强度 | [LibRaw 独立实测](v41/README.md) |
| Menon / DDFAPD, 2007 | 方向滤波后作后验方向决策，加入修正步骤 | 方向判断与色差稳定性 | Colour Demosaicing 0.2.6；含修正与不含修正两个选项 |
| RCD | 低通域比例修正，并使用多个方向梯度 | 圆形边缘、星点、过冲 | [librtprocess 独立实测](v42-reference/README.md) |
| AMaZE | 多步边缘与别名控制，关注拉链伪影 | 低噪声细节、高频纹理、运算成本 | [librtprocess 独立实测](v42-reference/README.md) |
| LMMSE / IGV | 利用局部统计或方差推断缺失采样 | 噪声与重建误差的相互作用 | 已调研；RawTherapee 有实现 |
| CNN / U-Net | 从训练对学习重建缺失颜色 | 训练域偏移、伪纹理、数据一致性 | 独立 59,811 参数残差 U-Net，附真实训练权重 |

## 本项目的 AHD 边界

2026-12-09 新增 Menon/DDFAPD（含修正及无修正）、OpenCV EA、OpenCV VNG 四个选项，总计八个传统选项与一个 CNN 选项。Menon 的两个选项是同一算法的修正步骤消融。

外部后端在输入周围补 8px、reflect 延拓，以偶数偏移保持 CFA 相位，计算后裁掉补边。Menon 使用 Colour Demosaicing 的 float64 运算，转为 float32 输出；所有后端恢复当前位置的实测 CFA 分量。OpenCV EA/VNG 接口分别采用 uint16/uint8；用 ROI 实际最小/最大值仿射编码，恢复尺度后输出浮点值，不直接把输入截到 0–1。缺失分量仍受整数舍入、整数饱和与 ROI 自适应范围影响；VNG 不适合当作原生高位深重建的等价比较。版本、位数、修正设置写入实验 manifest，时间包含编码/反变换与补边成本。已用常色、四种 CFA、奇数尺寸、超白/负值样本及库输出对照检查适配器。

实现依据：[Colour Menon 接口](https://colour-demosaicing.readthedocs.io/en/latest/generated/colour_demosaicing.demosaicing_CFA_Bayer_Menon2007.html)、[OpenCV 接口](https://docs.opencv.org/4.x/d8/d01/group__imgproc__color__conversions.html)、[OpenCV demosaicing 源码](https://github.com/opencv/opencv/blob/4.x/modules/imgproc/src/demosaicing.cpp)。通过已安装库调用，不复制第三方源码；Colour Demosaicing 为 BSD-3-Clause，OpenCV 保留其发行包与源码中的许可证声明。

实现保留 AHD 的主要可解释环节：

1. 用相邻绿色值与同色二阶导数得到水平、垂直绿色候选。
2. 为每个候选重建 R−G / B−G 色差。
3. 转为 D65 CIELab 代理空间。以 H 候选的横向差异和 V 候选的纵向差异构造亮度、色度阈值。
4. 计算四邻域同质性，汇总 3×3 邻域，选择分数较高的候选，平分时平均。
5. 执行两轮色差中值校正，每轮恢复已知传感器采样。

这是教学版 AHD，不是完整论文逐位复现，也不与 dcraw/LibRaw 等价。色差候选使用统一插值，Lab 使用固定 D65 RGB 代理，没有相机专属感知标定，也没有复制 LibRaw 的整型量化、tile 边界和优化代码。界面、图注和评分均保留这个说明。若用于论文比较，应另外固定并记录权威参考实现的版本。

Hamilton–Adams 也保留教学标记：绿色方向选择遵循该思路，后续色差是本项目统一的插值版本。

## 神经网络的可复现范围

输入为 9 通道：稀疏 RGB、3 通道 CFA mask、双线性 RGB。编码器 24 通道，下采样层 48 通道，带 skip connection 的解码器输出 3 通道残差；对已测量颜色使用 hard mask，保证数据一致性。参数总计 59,811。推理采用带 32px halo 的 384px tile，避免整张 RAW 的 GPU 显存峰值。

附带权重由 `train.py` 在本机训练：随机方向正弦纹理、斜边、渐变，随机色彩混合，四种 Bayer 排列；700 步，batch 8，seed 20261115。训练过程中没有读取用户照片或从网络下载模型。训练分布与固定评测图并不相同，但两者都是过程图像，不能当作自然图像泛化证明。它不是 Gharbi 等人的 DemosaicNet，也不是经过自然图像大数据集预训练的模型。CPU/GPU 数值重现性受 PyTorch、硬件与算子版本影响；附带 checkpoint 和 SHA256 可固定实际推理权重。

## ISP 数据契约

- 输入：可见区域的单平面 RGB Bayer RAW；使用 `raw_colors_visible` 的左上角确定排列，避免传感器边框改变相位。
- BLC：每个 2×2 采样位置独立扣除黑电平；`(DN−black)/(white−black)` 得到归一化线性量。
- 线性化：LibRaw 负责文件编码解包；默认 identity。用户可加载单调、归一化的 post-BLC LUT。相机 `tone_curve` 不是可任意当作逆响应使用的 LUT。没有完整解析所有 DNG opcode 或自定义压缩响应。
- WB：保留 G1/G2 独立增益；额外 RGB 增益乘在传感器域。不开启隐含自动亮度。
- 去马赛克：所有算法接收同一 float32 Bayer 平面；自写算法和 Menon 保留浮点范围，OpenCV 适配器的整型范围与量化限制见上文。
- CCM：从 LibRaw `cam_xyz` 系数构造 camera-from-sRGB，逐行归一化后求逆，参照 dcraw 的 `cam_xyz_coeff` 思路。它是近似日光校正，缺少双光源插值、色适应与相机风格；允许手动输入 3×3 矩阵。缺失或奇异矩阵明确回退 identity。
- 显示：可选 EV、Clip/Reinhard、精确分段 sRGB、Gamma 或 Linear。真实 RAW 保留传感器方向；不应用 EXIF 旋转，以免混淆 CFA 坐标。
- 边界：使用不改变 CFA 奇偶相位的 mirror 延拓。评测裁去 8px。

## 公平评测

有真值的实验：从线性 RGB 合成 Bayer，再重建。真实相机 RAW 没有完整三通道真值，不输出伪造的 PSNR/SSIM。RGB 上传按 sRGB 编码假设解码后再采样，只能研究重采样问题，不能代表真正传感器采集。

PSNR 和 SSIM 在 CCM 后、显示处理前的线性 RGB 计算，固定 data_range=1，保留过冲与负值。WB/CCM 同步应用到真值；不支持唯一 RGB 真值的情况（G1/G2 增益不一致、BLC 消融、额外黑电平偏移、自定义 LUT）返回 N/A。Chroma RMSE 只衡量 `(R−G, B−G)` 相对真值的误差，不是通用感知伪色标准。

速度统计排除导入、权重载入、首次 CUDA 初始化与一次预热，报告多次测量中位数。传统算法使用 SciPy CPU；CNN 使用 PyTorch CUDA（可用时），包含打包、传输、分块和结果回传。比较时应同时报告设备和 ROI 尺寸，不能把 GPU 优势归因于算法本身。

## 一手参考资料

- [Malvar, He, Cutler, High-quality linear interpolation for demosaicing of Bayer-patterned color images, Microsoft Research / ICASSP 2004](https://www.microsoft.com/en-us/research/publication/high-quality-linear-interpolation-for-demosaicing-of-bayer-patterned-color-images/)
- [Getreuer, Malvar-He-Cutler Linear Image Demosaicking, IPOL 2011](https://www.ipol.im/pub/art/2011/g_mhcd/)
- [Hirakawa & Parks, Adaptive Homogeneity-Directed Demosaicing Algorithm, TIP 2005](https://doi.org/10.1109/TIP.2004.838691)
- [Hamilton & Adams, European patent publication EP0732859A2](https://data.epo.org/publication-server/rest/v1.2/publication-dates/19960918/patents/EP0732859NWA2/document.pdf)
- [Menon, Andriani, Calvagno, Demosaicing With Directional Filtering and a posteriori Decision, TIP 2007](https://doi.org/10.1109/TIP.2006.884928)
- [RCD 作者代码与方法说明](https://github.com/LuisSR/RCD-Demosaicing)
- [AMaZE 原始实现，RawTherapee](https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/amaze_demosaic_RT.cc)
- [RawTherapee 官方算法说明](https://github.com/RawTherapee/RawPedia/blob/master/content/Demosaicing/index.md)
- [Gharbi et al., Deep Joint Demosaicking and Denoising, SIGGRAPH Asia 2016](https://groups.csail.mit.edu/graphics/demosaicnet/)
- [rawpy RawPy 数据接口](https://letmaik.github.io/rawpy/api/rawpy.RawPy.html)
- [LibRaw 数据结构](https://github.com/LibRaw/LibRaw/blob/master/doc/API-datastruct.html)
- [LibRaw cam_xyz_coeff 实现](https://github.com/LibRaw/LibRaw/blob/master/src/utils/utils_dcraw.cpp)

NumPy/SciPy 核心算法依据方法说明独立编写；新增 Colour/OpenCV 算法通过库适配器调用，没有复制第三方 demosaic 源码。依赖发行包保留各自的许可证。
