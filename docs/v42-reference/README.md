# P0-C｜独立浮点参考后端

本次实测 **librtprocess 的分块 RCD 与 AMaZE**，不是 rawpy 中的同名选项，不代表任何软件的默认显影。仅新增独立对照；未改 V4/V4.1 的代码或表格。机器信息、参数和聚合分数见 [backend.json](backend.json)，逐场景、相位、输入 SHA-256 和原生实测误差见 [results.csv](results.csv)。

## 复现（Windows x64，仓库根目录）

配置为已有 MSYS2 UCRT64 G++ 16.2.0 和项目 Python 3.13.15。源码子集已随附，无需联网、CMake、RawTherapee GUI 或新增 Python 包。

```powershell
$env:OMP_NUM_THREADS = '4'  # 重放 LibRaw；两个独立后端未启用 OpenMP
./.venv/Scripts/python.exe -B study_v42_reference.py
```

这会重建本目录的本机产物 reference.exe（不纳入 Git），再覆盖本目录两份结果。只编译一次供其他实验调用：

```python
from study_v42_reference import build, reference
build()  # 已构建且代码未变化时可省略
rcd = reference(raw, pattern, "RCD")
amaze = reference(raw, pattern, "AMaZE")
```

- 输入为归一化有限二维 Bayer，至少 8×8，限 [0,1]，RGGB/BGGR/GRBG/GBRG；不适用于未裁负值或超白的输入。小图用反射扩展到至少 64×64，左、上填充为偶数；宽度向上对齐至 4 以供 SIMD 边界读取，输出裁回。256² 基准不填充。输出为 H×W×3 float32 线性相机 RGB。无 WB 增益、CCM、自动亮度、降噪、曲线、输出截断或额外量化。
- [bridge.cc](bridge.cc) 独立进程经二进制管道交换 float32。RCD 按源码 scale=65536 乘入除出（2 的幂），其内核自身有 LIM01 输入和输出非负下限、9 px 边界插值；AMaZE 使用全幅、initGain/inputScale/outputScale=1、border=0，原生 3 px 边界插值。不能把 RCD 理解成允许负输出。两个算法都不走 dcraw/DNG 处理；只有复核旧基线的 LR-AHD 使用 DNG。
- Python 在任何修正前检查尺寸、有限性、全图实测点最大误差 <1e-6；通过后只把**实测通道**的浮点舍入误差归零，缺失通道不改。非法方法、缺程序、子进程非零退出、错误长度、异常数值均直接失败，不替换算法。每次调用含进程启动和拷贝，不宜拿总耗时与内核耗时排名。

## 同 RAW 核验

复用 [study_v41.py](../../study_v41.py) 的 cases 顺序、mosaic、seed=143（零噪声也采样）、[0,1] 裁切、15871 间隔、12 px 去边及 measure。每份量化 RAW 再通过黑电平 512、白电平 16383 的 DNG 重放 LR-AHD，校验实测值和 [原表](../v41/results.csv) PSNR。120 份最大差 4.99×10⁻¹¹ dB。CSV 的 raw_sha256 针对归一化 float32 小端 C 顺序字节。按 scene/noise/pattern 匹配，每对的哈希相同。

| 后端 | 五图 σ=0 PSNR / chroma | 五图 σ=0.01 PSNR / chroma | σ=0.01 最低相位平均 PSNR | Hubble σ=0 / 0.01 PSNR |
|---|---:|---:|---:|---:|
| RCD | 40.0291 / 0.013641 | 36.5504 / 0.016175 | BGGR 36.5107 | 39.1353 / 37.5996 |
| AMaZE | 40.5557 / 0.012698 | 36.7487 / 0.014987 | BGGR 36.6894 | 38.7053 / 37.1975 |

五图指原版前五张彩色裁切，每档 5×4 等权平均，PSNR 峰值 1、单位 dB，chroma 是 R−G、B−G 误差联合 RMSE。主分数不裁输出；clipped_psnr 单列。AMaZE 五图均值较好，但 Hubble 上 RCD 两档更高。单一合成种子与老裁切仅作回归，不是新盲测或实拍结论。

- 30 组 × 4 相位 × 2 方法 = 240 行，原生实测最大偏差 RCD 0、AMaZE 5.96×10⁻⁸，适配后均逐点相等。全图输出范围分别 [0,1.64068]、[−0.34667,1.53397]。
- 另测每算法 12 个彩色/灰色平场（8²、65×67、256² × 四相位），RGB 最大绝对误差分别 1.25×10⁻⁶、1.14×10⁻⁶ 以内；检查不同通道比例及暗灰，未发现通道交换或显示变换。额外手工验证 32 份非连续随机输入（8²、31×35、65×67、255×257），检查输入不变、输出尺寸/类型/有限和实测精确相等；6 个 Python 无效输入及 1 个程序非法方法均拒绝。

## 来源与许可

- [Luis Sanz 原始 RCD 2.3](https://raw.githubusercontent.com/LuisSR/RCD-Demosaicing/0aa9d6e234f55adb0abf55a82be371ad32dbc60d/rcd_demosaicing.c) 是 dcraw 的 CLASS rcd_demosaicing()，依赖全局 CFA、image 和 border_interpolate，写回 ushort/CLIP；[仓库许可证](https://raw.githubusercontent.com/LuisSR/RCD-Demosaicing/master/LICENSE) 为 GPLv3。未运行作者提供的 dcraw 二进制，也不声称分块版与之逐位相同。
- [RawTherapee AMaZE 上游](https://raw.githubusercontent.com/RawTherapee/RawTherapee/dev/rtengine/amaze_demosaic_RT.cc) 为 Emil Martinec、Ingo Weyrich 等的 RawImageSource::amaze_demosaic_RT，依赖引擎上下文，文件头 GPLv3 或更新版。该开发分支仅供核查来源，不参与构建。
- 实际编译的是 [CarVac/librtprocess 固定提交](https://github.com/CarVac/librtprocess/commit/9a858270acb2096e2e403d932760ee688fcac425) 的 [RCD](vendor/librtprocess/src/demosaic/rcd.cc)、[AMaZE](vendor/librtprocess/src/demosaic/amaze.cc)、border.cc 和所需头文件：[浮点接口](vendor/librtprocess/src/include/librtprocess.h)。vendor 中 15 个文件均按该提交 Git blob SHA 核对，原样保存。库整体 GPLv3，核心文件头 GPLv3 或更新版，部分 SLEEF 衍生文件为 Boost 1.0；保留[许可全文](vendor/librtprocess/LICENSE.txt)和版权声明。桥接源文件使用 GPLv3 或更新版。此为独立实验，未链接进项目应用；对外分发前需按许可证核查相应源码、声明与分发义务。
- 已装 rawpy 0.28.0 / LibRaw 0.22.2 的两个 GPL pack 均关闭，AMAZE、LMMSE 的 isSupported=False，枚举无 RCD；可用 LINEAR/VNG/PPG/AHD/DCB/DHT/AAHD。未跑 LMMSE。环境还包括 NumPy 2.5.5、SciPy 1.18.1、colour-demosaicing 0.2.6。没有安装系统软件。
