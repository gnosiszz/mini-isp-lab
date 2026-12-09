"""Plain-language notes for the image-formation microscope in the UI."""

STAGE_GUIDE = {
    "RAW (DN)": {
        "title": "传感器读数：每个像素只测一个颜色",
        "purpose": "微透镜把光送到光电二极管；光子转成电荷，读出电路与 ADC 把它记成 DN 数值。像素上方的 Bayer 彩色滤镜只让 R、G、B 中的一种通过，所以 RAW 不是一张暗淡的 RGB 照片，而是一张交错的单通道测量表。",
        "formula": "DN = ADC(光电荷 + 暗电流 + 读出噪声)",
        "note": "这条实验管线从解码后的 RAW 开始；镜头成像、光子统计和 ADC 噪声不会被后续算法重新模拟。伪彩预览按 CFA 位置给单通道读数着色，像素读数仍是原始 DN。",
    },
    "BLC (DN)": {
        "title": "黑电平扣除：把传感器的零点移回零",
        "purpose": "即使没有光，传感器读数也可能高于 0。黑电平是这个基线；按 CFA 的四个位置分别扣除，避免把基线误当成图像亮度。",
        "formula": "S = max(DN − black_level, 0)",
        "note": "黑电平可能因 R、G1、G2、B 位置而不同。这里的 DN 数值保留在表中；预览为了可看性按白电平归一化。",
    },
    "Linear": {
        "title": "线性化与归一化：把码值换成相对光强",
        "purpose": "扣除黑电平后，用有效满阱范围归一化。线性 RAW 中，数值大约翻倍代表接收的光也翻倍。若提供单调 LUT，则在这里展开用户指定的传递曲线。",
        "formula": "L = S / (white_level − black_level)，其中 S = max(DN − black_level, 0)",
        "note": "LibRaw 已解码的 RAW 默认按线性值处理；相机 JPEG 的 tone curve 不会被误当作 RAW 线性化曲线。",
    },
    "White balance": {
        "title": "白平衡：补偿不同颜色滤镜的响应",
        "purpose": "同一束白光经过红、绿、蓝滤镜后读数不同。白平衡先在稀疏 Bayer 网格上放大较弱的颜色，让中性物体的颜色趋于一致。",
        "formula": "L′(x,y) = L(x,y) × gain[CFA(x,y)]",
        "note": "增益会同时放大信号和噪声；若绿色增益或采样位置不同，G1 与 G2 也可以分开观察。",
    },
    "Demosaic": {
        "title": "去马赛克：从邻居估算缺失的两个颜色",
        "purpose": "每个位置只实测了一个颜色。算法利用周围像素的方向、梯度或局部相似性，补出另外两个颜色，形成每像素都有 R、G、B 的图像。",
        "formula": "(R,G,B) = 估计值；当前位置实测的 CFA 分量保持不变",
        "note": "Bilinear 用邻域加权平均；MHC 用 5×5 滤波；Hamilton–Adams 沿梯度较小方向插值；AHD 比较候选同质性；Menon 用方向滤波、后验决策及可选修正；EA 使用边缘方向，VNG 按梯度选择方向。OpenCV EA/VNG 分别经过 16/8 位量化；Tiny U-Net 为过程纹理演示模型。",
    },
    "CCM": {
        "title": "色彩校正矩阵：把相机颜色映射到显示颜色空间",
        "purpose": "相机的 RGB 原色不等于标准显示 RGB。3×3 矩阵将每个相机 RGB 向量转换到目标线性色彩空间。",
        "formula": "RGB_linear = CCM × RGB_camera",
        "note": "矩阵乘法可能产生小于 0 或大于 1 的值。它们会保留在浮点处理中，太早截断会损失颜色信息，也会让算法评分不公平。",
    },
    "Display": {
        "title": "显示变换：把场景线性光变成屏幕码值",
        "purpose": "曝光调节整体亮度，Tone mapping 管理高光范围，最后使用 sRGB 或 Gamma 曲线编码，得到显示器能呈现的像素值。",
        "formula": "线性 RGB → 曝光 → Tone mapping → sRGB / Gamma",
        "note": "这是显示结果，不再是与场景光强成正比的线性数据。质量指标在此之前计算；显示曲线只负责观看。",
    },
}


STAGE_SHORT = {
    "RAW (DN)": "RAW 读数",
    "BLC (DN)": "黑电平",
    "Linear": "线性化",
    "White balance": "白平衡",
    "Demosaic": "去马赛克",
    "CCM": "色彩矩阵",
    "Display": "显示编码",
}
