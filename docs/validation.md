# 验证记录

日期：2026-11-15（Asia/Shanghai）。

- 完整测试：`python run.py test`，**63 passed in 11.87s**。
- 传统算法：四种 CFA 常色、斜坡、旋转等价、已测量采样保留、MHC 已知脉冲系数、非法输入。
- 管线：空间黑白电平、G1/G2 增益、偶数 ROI、CCM 方向与浮点超范围、显示参数不改变线性评分、sRGB 回转、真值可用性。
- 神经网络：四种 CFA 的奇数尺寸、HDR 采样一致性、偶数/奇数整帧与分块结果一致性（float32 绝对容差 1e-5，推理关闭 TF32）。
- 实际解码：四种 CFA 的自生成 DNG，经 rawpy/LibRaw 解包后 Bayer 数组、电平、CCM 回读一致；不是 mock 测试。
- 导出：ZIP 中的 JSON、NPY 和 16-bit TIFF 重新打开，浮点与原始采样保持一致，完美 PSNR 的 Infinity 有明确 JSON 表示。
- 应用：Streamlit AppTest 默认视图、算法/CFA/管线控件、耗时基准、实验打包均通过。
- 浏览器：已观察真实网页加载五种算法输出，操作 400% 倍率、A/B 划分和拖动；截图见 `results/app_preview.jpg`。
- 报告：四场景 × 五算法，512×512，预热 1 次、重复 5 次，重新生成 PNG、400% 拼图、交互 HTML、CSV/JSON/Markdown 和 README 数据表。

测试使用本机 Python 3.13.14，依赖快照见 `requirements-lock.txt`。Streamlit 的测试运行器需要本机 loopback socket，测试与预览服务在允许本机 socket 的执行环境运行。没有发布到远程站点或上传用户 RAW。

验证边界：未对所有品牌相机 RAW 做兼容测试；没有自然图像预训练或标准自然图像数据集上的 SOTA 验证。AHD 与 Hamilton–Adams 是已明确标注的教学实现，不与 LibRaw 对应实现逐位等价。

## 自由选区更新

- `python run.py test tests/test_roi.py`：4 passed，验证图像边界、偶数 CFA 对齐、旧图片事件拒绝、实际裁剪像素与整图预览。
- `python run.py test tests/test_app.py`：3 passed，验证原有默认视图/基准/导出及新增的坐标输入、居中、扩大 ROI 后的坐标限制。
- 浏览器实测：在 512×512 整图中选择 256×256 ROI，点击后坐标更新为 `(256,212)`；拖动后更新为 `(164,126)`，主页面处理范围同步为 `X 164–420, Y 126–382`，下方算法结果随选区更新。
- 实际截图：`results/roi_selection.jpg`。整图定位预览采用 2×2 Bayer 采样的快速预览，最终重建仍使用选区内的原始 Bayer 像素。

## 内置 ISO 12233 标靶样例

- 主页面默认加载 `assets/samples/iso12233_5852`，包含 1792×1184 的 uint16 Bayer 裁剪、索尼标靶裁剪参照和五组细节图；不依赖存储卡、完整场景照片或原始 ARW。
- `test_samples.py` 与 `test_pipeline.py`：11 passed，验证裁剪尺寸、像素 SHA256、参照范围、共同显示曲线不改变线性重建，以及不将索尼成片误当真值。
- `test_app.py`：4 passed，验证默认样例、基准与导出、切换合成源、坐标与 ROI、选择标靶细节以及关闭共同亮度曲线。
- 浏览器已观察默认标靶预览及索尼 + 五算法同步视图，未出现完整场景照片；实图见 `results/iso12233_builtin_sample.jpg`。本地服务已重启加载新管线配置。
- 独立 5852 对比报告的预览也改为 `sony_chart_original.png` 标靶裁剪。
