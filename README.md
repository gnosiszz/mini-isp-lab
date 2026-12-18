# Mini-ISP Lab

![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11–3.13-3776AB)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![Local processing](https://img.shields.io/badge/Processing-local-16786B)

**Interactive Bayer RAW processing and image quality analysis.** Compare demosaicing algorithms, inspect individual pixels and measure slanted-edge MTF, chroma errors and noise spectra locally.

[快速启动](#直接运行) · [SensorSim 导入](#接入-sensorsim-05) · [多斜边分析](#多斜边与绿色通道) · [画质评测](#画质评测--image-quality-lab) · [算法说明](docs/algorithms.md) · [基准结果](docs/results/benchmark.json) · [研发交接](docs/V4_HANDOFF.md)

一个可以逐阶段检查、逐像素比较的 Bayer RAW 实验台。首次运行即可使用内置实拍标靶，无需准备相机文件。图像处理与可选 CNN 推理均在本机完成。

**第一次使用**　打开「画质评测」→ 选择「斜边 SFR」→ 切换「预览算法」。观察同一条边缘的局部放大图，再对照 MTF、ESF 和 LSF 曲线。上传完整照片后可切换到 LW/PH。

可选 **Bilinear、Malvar–He–Cutler、Hamilton–Adams、AHD 教学版、Menon/DDFAPD、Menon 无修正版、OpenCV Edge-Aware、OpenCV VNG、Tiny U-Net** 共九个重建选项（含 Menon 的一个消融变体）。前四项独立实现；Menon 使用 Colour Demosaicing 0.2.6，EA/VNG 使用 OpenCV。PPG、DCB 已通过 LibRaw 独立实测，RCD、AMaZE 已通过 librtprocess 实测，LMMSE、IGV 仍为调研项，详见 [实现与参考资料](docs/algorithms.md)。

另提供实验性 **Chroma Collapse Debayer（CCD）**：在「同步比较」中可选 Balanced / Clean / Extreme 及 CFA 对照；当前为**视觉干净优先**调校，主动牺牲高频真实颜色和细节来压制伪色、彩色摩尔纹与折叠色块（Balanced 保留较多细节，Clean 推荐日常干净档，Extreme 为柔和的 Digital OLPF 风格）。诊断图见「像素比较」底部，完整数据、收益与代价见 [CCD 实验报告](docs/ccd-study/README.md)。

**整数后端的比较限制**：OpenCV EA 使用 16 位，VNG 仅支持 8 位。适配器将当前 ROI 实际范围（包括负值和超白值）仿射映射到整数，再反变换恢复尺度；原始实测 CFA 分量精确保留，缺失分量含量化与整数饱和误差。量化范围会随 ROI 改变，因此这些结果不等于原生浮点或原生相机位深的同名算法。导出 manifest 包含库版本、量化位数与 Menon 修正设置。下方合成场景拼图包含九种重建结果和真值。

## 接入 SensorSim 0.5

在 SensorSim 的「CMOS 尺寸实验」选择斜边等场景，点击「导出三路 RAW · ZIP」。在本项目侧栏将图像来源切换为「SensorSim 模拟 RAW」，上传原始 .sensorsim.zip，无需解压。读出路径可切换原生大像素、数字合并、理想电荷合并。算法和 ISP 参数由本项目控制。

当前 v1 读取 RGGB 输出窗口，保留原始 DN、黑白电平、曝光和窗口位置，使用单位白平衡和单位颜色矩阵。线性参考已按曝光和满阱归一化并裁剪。ROI 坐标相对导入窗口，LW/PH 使用完整输出网格高度。请勿上传普通裸 RAW、成组 Bayer 或重新压缩的文件。

## 直接运行

需要 Python 3.11–3.13。创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\start.ps1
```

打开 [Mini-ISP Lab](http://127.0.0.1:8517)。默认载入 **DSC05852 的 ISO 12233 标靶样例**，无需上传文件或连接存储卡；也可切换合成场景。服务仅绑定 `127.0.0.1`。

内置资源仅包含 **1792×1184 的标靶区域**：真实 Bayer 裁剪、相机黑白电平/WB/CCM、索尼标靶成片参照和五组原生 400% 细节拼图。没有打包整张场景照片或原始 ARW。样例坐标相对于标靶裁剪，可拖动选框、切换算法、查看 CFA 或导出。索尼参照不作为 PSNR/SSIM 真值；可关闭“共同亮度曲线”查看简化 ISP 的原始显示结果。

在“像素比较”内可切换 **实拍 RAW / PDF 标靶原图**。PDF 来源为本机下载的 `ISO_12233-reschart.pdf`，图面署名 Stephen H. Westin / Cornell University，原 PDF、Poppler 渲染 PNG 与 SHA256 记录位于 `assets/samples/iso12233_pdf/`。PDF 页面直接从矢量渲染为长边 6000 像素，保持原比例居中放入 6000×4000 白色画布；空余区域补白，不拉伸。PDF 模式按这份完整画布取样，逆 sRGB 后生成 Bayer 数据；原图作为该栅格尺寸下的配对真值，同屏查看重建与误差。评分不代表镜头、印刷或相机系统的分辨率。实拍模式可展开 PDF 全貌，但不会直接与未配准的 PDF 计算质量分数。运行时无需 PDF 渲染依赖。

**成像显微镜**按 RAW → BLC → 线性化 → 白平衡 → 去马赛克 → CCM → 显示编码逐步展示输入与输出。选择一个像素坐标后，可查看 CFA 颜色、该阶段的真实数值和 7×7 邻域的 20 倍最近邻放大图。显示预览会为 Bayer 单通道采样着伪彩，但不改动管线数值；镜头、光子统计和 ADC 采集在 RAW 进入前发生，因此会作为流程边界讲解，而不伪装成软件模拟结果。

![内置 ISO 12233 标靶样例](docs/results/iso12233_builtin_sample.jpg)

也可直接启动：

```powershell
python run.py app
```

CNN 是可选依赖：根据 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装匹配本机硬件的版本，然后运行 `python run.py train --steps 700`。缺少 PyTorch 或权重时，界面仍可使用八个传统重建选项，不会把随机初始化网络当作模型结果。

`run.py` 在虚拟环境中使用该环境内的依赖，不混用不同 Python ABI 的 wheel。

## 画质评测 · Image Quality Lab

打开「画质评测」，在页内单选或多选算法，独立于侧栏同步比较。首项决定自动寻边位置，比较时建议保持首项不变。先在整图定位处理 ROI，再在评测页选择 48–256 px 的方框。局部 X/Y 相对于处理 ROI 左上角，JSON 记录原图坐标、配置、指标和斜边曲线。

上传 RAW 或 RGB 文件后，斜边表格与 MTF 横轴可切换 LW/PH 和 cy/px。每周期对应两条线宽，LW/PH = 2 × cy/px × 完整图高。RAW 使用传感器方向的可见高度；RGB 按存储方向全分辨率解码为 8 位 sRGB，可单选「上传原图」测量成片。大图会占用更多内存。内置样例只有标靶裁剪，无法换算整幅 LW/PH。每次测量只描述所选斜边，不能代表整幅图的平均分辨率。

- **斜边 SFR** 使用首个算法的线性亮度自动搜索单条边缘。检查绿色框和放大图，必要时取消自动定位，选取偏离水平或竖直 2°–22° 的直边。所有算法共享同一拟合几何。按法向距离以 0.25 px 分箱，归一化 ESF，差分得到 LSF，加 Hamming 窗后做 FFT 并校正差分响应。MTF50/10 单位为周期/像素，未过阈值记为 null。过冲和下冲相对亮暗平台差计算，噪声会影响极值。实拍反映整条成像链，仅供对比实验，未经 ISO 12233 合规验证。
- **色度热力图** 计算 R−G 和 B−G 两个分量的均方根。有配对真值时先扣除真值 RGB，无真值时只描述色度。建议用 PDF 黑白标靶观察重建伪色。
- **平场噪声谱** 手动选择均匀区域。亮度去除拟合平面后计算标准差，二维 Hann 窗频谱按窗能量归一化。单张图无法区分纹理、固定图样与随机噪声。

### 多斜边与绿色通道

打开「画质评测」→「斜边 SFR」，选择有重建结果的算法。如果同时选择了「上传原图」，请先取消它，再切换测量通道。

| 目标 | 选择 | 如何读结果 |
|---|---|---|
| 比较单条边缘的绿色响应 | 绿色 G 对照 | RAW G 合并白平衡前的 G1、G2 实测点，重建 G 取颜色矩阵转换前的相机绿色 |
| 检查画面不同位置的解析力 | 原生多斜边 · 全幅分析 | 选择「全画面 RAW」或「当前区域 RAW + 重建 G」，点击「检测并测量全部方块」。可查看有效边、热力图、径向与切向统计，导出 CSV |
| 和外部测量工具交叉检查 | 多斜边批测 · Mapper | 仅分析当前处理区域，使用共同边比较。需另装 MTF Mapper 并将命令行程序 `mtf_mapper` 加入 PATH，原生分析可独立运行 |

请使用有深色倾斜方块的标靶。按实际传感器或模拟输出网格填写像素间距，界面默认值对应 Z8。换算关系为 `lp/mm = cy/px × 1000 / 像素间距（μm）`。热力图空白表示没有有效采样。接近 45° 的边可能出现相位重复，导出后先检查质量标记。

## 实验内容

```text
rawpy / LibRaw 解包可见 Bayer 阵列
    ↓
逐采样位置 BLC → 归一化 / 可选线性化 LUT → WB（含独立 G1/G2）
    ↓
可切换的去马赛克算法
    ↓
3×3 CCM → 浮点线性 RGB ──────────→ PSNR / SSIM / Chroma RMSE
    ↓
显示 EV → Clip / Reinhard → sRGB / Gamma / Linear
```

- **同步像素视图**：100% / 200% / 400% / 800%，最近邻显示；总览点击定位，拖动任意面板同步平移，显示 RGB 读数。
- **A/B 划分**：前两个所选算法共享坐标，用滑块逐像素观察差异。
- **原生 CFA 通道**：独立查看 R/G1/G2/B 的原始半尺寸采样网格及统计。
- **管线检查**：逐阶段图像、直方图、数据类型、负值与超白值比例；CCM、黑电平、WB、曝光、传递函数可修改。
- **输入**：四类过程测试图、RGB 逆 sRGB 后重采样、LibRaw 支持的真实 Bayer RAW；相机 RAW 以传感器方向显示。
- **自由选区**：主页面显示整图定位预览，点击任意位置或拖动绿色选框，松开后同步更新所有算法；可用方向键微调、精确输入 X/Y，或一键居中。ROI 边长 256–1024px，偶数原点，不对 RAW 缩放；切换图片、调整尺寸时自动限制选框范围。
- **实验导出**：PNG 显示图、16-bit 线性 TIFF、无截断 float32 NPY、Bayer 输入、可用时的真值、配置与指标 JSON。

浏览器验证的 A/B 视图：

![Mini-ISP 网页预览](docs/results/app_preview.jpg)

整图点击、拖动自由选择处理位置：

![整图自由选区](docs/results/roi_selection.jpg)

## 400% 细节对比

每张图都使用相同的 96×96 源像素中心裁剪，以最近邻放大到 384×384。没有加入锐化或按算法分别调整对比度。图中的 AHD、Hamilton–Adams 是教学实现，Tiny U-Net 仅用过程纹理训练。

### 小字标靶 · Sonnet 18

在「合成测试图」中选「小字标靶 / Sonnet 18」，尺寸选 512，噪声设为 0。标靶采用[莎士比亚《十四行诗》第 18 首前四行](https://www.folger.edu/explore/shakespeares-works/shakespeares-sonnets/)，按 14、12、10、9、8、7 px 排印，交替使用黑字与反白字。建议对照同一行的不同算法，观察字母 e 的开口、i 的圆点和撇号周围的彩边。字号与极性同时变化，跨行差异不能单独归因于字号。

使用 Pillow 内置字体，以 4 倍分辨率绘制并做面积平均，生成三通道相同的线性真值后再采样 Bayer。小尺寸居中裁剪，大尺寸平铺，字号保持不变。400% 拼图中心为 10 和 9 px 两档。页面明暗分界也计入全图指标。

[完整原图](docs/results/text_reference.png) · [小字交互对比](docs/results/text_comparison.html)

![小字 400% 对比](docs/results/text_400pct.png)

### 其他场景

织物：细纹理与伪色。

![织物 400% 对比](docs/results/fabric_400pct.png)

斜边：颜色拉链与边缘重建。

![斜边 400% 对比](docs/results/edges_400pct.png)

另有 [Zone plate](docs/results/zone_400pct.png)、[彩色边缘](docs/results/color_400pct.png)，以及可离线打开的 [交互对比 HTML](docs/results/interactive_comparison.html)。

## 实测数据

本轮九种算法均在 CPU 上运行，环境为 Windows 11、Python 3.13.15、NumPy 2.5.5、SciPy 1.18.1 和 PyTorch 2.16.0+cpu。详见[环境与算法信息](docs/results/benchmark.json)。旧版 CNN 使用 CUDA，耗时不可直接比较。

每个场景使用 512×512、RGGB、14-bit 合成 Bayer，无额外噪声，WB/CCM 为恒等变换。质量指标在线性 RGB 上计算，裁去 8px 边界，数据范围为 1，不预先截断过冲。仅测去马赛克耗时，预热 1 次后取 5 次中位数，CNN 包含打包和输出转换。ms/MP 按本次图像面积折算。

<!-- BENCHMARK:START -->
| 场景 | 算法 | PSNR / dB ↑ | SSIM ↑ | 去马赛克 / ms ↓ |
|---|---|---:|---:|---:|
| 织物 | Bilinear | 17.77 | 0.6593 | 39.59 |
| 织物 | Malvar–He–Cutler | 22.34 | 0.9033 | 29.14 |
| 织物 | Hamilton–Adams | 18.21 | 0.8079 | 41.56 |
| 织物 | AHD | 21.14 | 0.9049 | 469.56 |
| 织物 | Menon / DDFAPD | 25.46 | 0.9651 | 188.36 |
| 织物 | Menon / 无修正 | 24.77 | 0.9588 | 103.10 |
| 织物 | OpenCV Edge-Aware / 16-bit | 17.26 | 0.6277 | 19.03 |
| 织物 | OpenCV VNG / 8-bit | 20.62 | 0.8436 | 20.21 |
| 织物 | Tiny U-Net (procedural) | 19.63 | 0.8178 | 326.31 |
| 斜边 | Bilinear | 27.26 | 0.9772 | 37.96 |
| 斜边 | Malvar–He–Cutler | 34.64 | 0.9924 | 25.99 |
| 斜边 | Hamilton–Adams | 42.50 | 0.9990 | 32.22 |
| 斜边 | AHD | 46.93 | 0.9996 | 350.15 |
| 斜边 | Menon / DDFAPD | 45.82 | 0.9995 | 193.40 |
| 斜边 | Menon / 无修正 | 43.70 | 0.9992 | 119.50 |
| 斜边 | OpenCV Edge-Aware / 16-bit | 27.87 | 0.9807 | 20.98 |
| 斜边 | OpenCV VNG / 8-bit | 38.56 | 0.9974 | 23.51 |
| 斜边 | Tiny U-Net (procedural) | 31.40 | 0.9858 | 288.49 |
| 小字 | Bilinear | 20.10 | 0.8873 | 23.78 |
| 小字 | Malvar–He–Cutler | 24.37 | 0.9289 | 19.21 |
| 小字 | Hamilton–Adams | 26.08 | 0.9739 | 31.09 |
| 小字 | AHD | 30.53 | 0.9899 | 249.17 |
| 小字 | Menon / DDFAPD | 29.47 | 0.9860 | 169.15 |
| 小字 | Menon / 无修正 | 28.09 | 0.9815 | 83.18 |
| 小字 | OpenCV Edge-Aware / 16-bit | 20.04 | 0.8930 | 16.45 |
| 小字 | OpenCV VNG / 8-bit | 23.65 | 0.9550 | 17.69 |
| 小字 | Tiny U-Net (procedural) | 22.57 | 0.9022 | 287.32 |
<!-- BENCHMARK:END -->

全部五场景结果：[Markdown 表格](docs/results/benchmark.md) / [CSV](docs/results/benchmark.csv) / [JSON](docs/results/benchmark.json)。彩色锐利边缘上，双线性 PSNR 为 30.34 dB，MHC 为 27.18 dB；没有人为筛掉不符合预期的场景。排序受频率、颜色相关性和训练分布影响。

真实 RAW 没有配对 RGB 真值，PSNR/SSIM 显示 N/A。用户修改 WB/CCM 时同步变换合成真值；BLC 消融、非零黑电平偏移、自定义 LUT 或 G1/G2 增益不一致时不报告不匹配的质量分数。显示曝光、Tone 和 Gamma 不改变评分。

## 神经模型

`mini_isp/neural.py` 的 Tiny U-Net 共 **59,811 参数**。9 通道输入包含稀疏 RGB、CFA mask 和双线性基线；网络预测缺失颜色的残差，hard mask 保留已测量采样。推理采用 384px tile、32px halo，支持 CPU 和 CUDA。

已附本地生成的 `models/procedural_demo.pt` 与 [训练记录](models/procedural_demo.json)：700 步、batch 8、seed 20261115，训练数据为随机方向波纹、斜边与渐变，不读取用户照片。checkpoint SHA256：

```text
7739ec39176f94b6adb90fd0136316984b3d9e1ff0224a437e353e6354267b71
```

它是可以训练、载入、分块推理和量化比较的神经网络演示；没有自然图像预训练，也不声称复现 DemosaicNet 或取得 SOTA。固定合成评测不能证明真实 RAW 泛化能力。训练后的权重较小，在当前目录保留；`.gitignore` 默认排除二进制权重，若发布仓库可用 release asset 或单独显式追踪。

## 复现与验证

```powershell
python run.py test
python run.py train --steps 700 --seed 20261115
python run.py report --size 512 --repeats 5 --require-cnn
```

`report` 重新生成数据表、每算法 PNG、400% 拼图与独立交互 HTML。--require-cnn 要求已安装 PyTorch 且权重可用，否则在写入前退出。仅运行传统算法时可省略该选项。改变权重后需要重新生成报告，不要把旧表格当作新模型测量值。

测试覆盖：四种 CFA 的常色和线性斜坡重建、90° 旋转一致性、测量值保留、MHC 脉冲响应、黑白电平与独立绿色增益、CCM 矩阵方向、显示与评测分离、CNN 奇数尺寸与 tile 接缝、真实 LibRaw 解码入口的四种 CFA DNG 回读、可重新打开的 TIFF/NPY/ZIP、Streamlit 控件/基准/导出。另已在浏览器操作 400% 倍率、A/B 划分和同步拖动。

真实相机格式的兼容性以本机 LibRaw 支持为准。本轮自动化解码验证使用自行生成的 DNG，未对所有品牌的 RAW 做兼容性测试。X-Trans、Quad/Nona Bayer、Foveon 不在此版支持范围。相机颜色是可解释的近似 CCM 管线，没有厂商 profile、双光源标定、完整 DNG opcode、降噪或镜头校正；不能视为商业 RAW 显影器的色彩替代。

## 代码地图

```text
app.py                 Streamlit 控制台与实验导出
mini_isp/
  algorithms.py        算法注册表与四种独立传统重建
  extra_algorithms.py  Menon / OpenCV 适配器
  pipeline.py          RawFrame / PipelineConfig / 显式处理阶段
  sources.py           rawpy 导入、合成图、RGB remosaic、CCM
  neural.py            小型 U-Net、权重验证与分块推理
  sensorsim.py         SensorSim v1 三路 RAW 与线性参考图导入
  green_sfr.py         稀疏绿色采样与 MTF Mapper 批测
  chart.py / chart_ui.py  原生方块定位、分通道测量和全幅热力图
  metrics.py           线性域质量与预热后耗时
  viewer.html          同步 canvas 像素视图
  roi.py               整图定位预览、CFA 对齐与选区回传
  roi_component/       点击/拖动选择原图处理位置
  samples.py           加载独立的内置标靶 RAW 样例及索尼参照
assets/samples/        仅标靶区域的便携数据，不依赖完整照片/ARW
  export.py            实验归档与非有限值 JSON 处理
train.py               可复现的过程纹理训练
report.py              数据表与对比图生成
tests/                 数值、解码、模型、导出与应用测试
docs/algorithms.md     算法调研、实现差异与一手引用
```

扩展算法只需实现 `fn(bayer_float32, pattern) -> linear_camera_rgb` 并注册到 `ALGORITHMS`，即可共享输入、WB/CCM、可视化和评测。尽量保留原始 CFA 采样，不在输出前隐藏 clip、锐化、降噪或自动亮度。

新增评测算法可参考 [数值实现](mini_isp/iq.py)、[界面与导出](mini_isp/iq_ui.py) 和 [合成斜边验证](tests/test_iq.py)。

## 研究与复现

[索尼实拍 V4 对照](docs/sony-v4/details.png) · [虚拟 OLPF 独立实验](docs/sony-olpf/details.png)

[研发交接](docs/V4_HANDOFF.md) 汇总了 V4.2 的调用方式、参考算法、测试和已知局限。V5 仅提供实验源码，未附训练权重。下列实验独立于上方常规九算法基准，评测输入、评分区域和输出分辨率各有不同。

| 方向 | 报告和数据 |
|---|---|
| 当前去马赛克实验 | [V4.2 联合色差约束](docs/v42/README.md) · [多种子结果](docs/v42/tables.md) · [索尼实拍](docs/v42/sony_400pct.png) |
| 参考算法及失败分析 | [RCD / AMaZE](docs/v42-reference/README.md) · [星点亮核与色环](docs/v42-points/README.md) · [未采用的 V4.3 门控](docs/v43-development/README.md) |
| 历史基线 | [文字、相位与 AHD](docs/text-study/README.md) · [V3](docs/raw-gate/README.md) · [V4](docs/bayer-study/README.md) · [V4.1 与 LibRaw](docs/v41/README.md) |
| 二倍重建 | [SR2× 模型、结果与复现](docs/sr2x/README.md) |
| 独立研究 | [CCD 与 Digital OLPF](docs/ccd-study/README.md) |
