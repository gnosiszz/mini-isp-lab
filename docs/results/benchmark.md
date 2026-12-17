| Scene | Algorithm | PSNR (dB) | SSIM | Chroma RMSE | Median (ms) | Device | ms/MP |
|---|---|---:|---:|---:|---:|---|---:|
| fabric | Bilinear | 17.77 | 0.6593 | 0.13158 | 39.59 | cpu | 151.02 |
| fabric | Malvar–He–Cutler | 22.34 | 0.9033 | 0.07919 | 29.14 | cpu | 111.15 |
| fabric | Hamilton–Adams | 18.21 | 0.8079 | 0.11520 | 41.56 | cpu | 158.52 |
| fabric | AHD | 21.14 | 0.9049 | 0.08011 | 469.56 | cpu | 1791.21 |
| fabric | Menon / DDFAPD | 25.46 | 0.9651 | 0.05320 | 188.36 | cpu | 718.54 |
| fabric | Menon / 无修正 | 24.77 | 0.9588 | 0.05949 | 103.10 | cpu | 393.29 |
| fabric | OpenCV Edge-Aware / 16-bit | 17.26 | 0.6277 | 0.14785 | 19.03 | cpu | 72.60 |
| fabric | OpenCV VNG / 8-bit | 20.62 | 0.8436 | 0.09314 | 20.21 | cpu | 77.10 |
| fabric | Tiny U-Net (procedural) | 19.63 | 0.8178 | 0.09981 | 326.31 | cpu | 1244.77 |
| edges | Bilinear | 27.26 | 0.9772 | 0.04347 | 37.96 | cpu | 144.81 |
| edges | Malvar–He–Cutler | 34.64 | 0.9924 | 0.02004 | 25.99 | cpu | 99.13 |
| edges | Hamilton–Adams | 42.50 | 0.9990 | 0.00760 | 32.22 | cpu | 122.90 |
| edges | AHD | 46.93 | 0.9996 | 0.00397 | 350.15 | cpu | 1335.70 |
| edges | Menon / DDFAPD | 45.82 | 0.9995 | 0.00590 | 193.40 | cpu | 737.75 |
| edges | Menon / 无修正 | 43.70 | 0.9992 | 0.00765 | 119.50 | cpu | 455.86 |
| edges | OpenCV Edge-Aware / 16-bit | 27.87 | 0.9807 | 0.04556 | 20.98 | cpu | 80.02 |
| edges | OpenCV VNG / 8-bit | 38.56 | 0.9974 | 0.01496 | 23.51 | cpu | 89.68 |
| edges | Tiny U-Net (procedural) | 31.40 | 0.9858 | 0.02569 | 288.49 | cpu | 1100.51 |
| zone | Bilinear | 9.88 | 0.3358 | 0.37801 | 36.72 | cpu | 140.08 |
| zone | Malvar–He–Cutler | 12.46 | 0.6800 | 0.30547 | 26.36 | cpu | 100.56 |
| zone | Hamilton–Adams | 9.98 | 0.5172 | 0.34099 | 48.76 | cpu | 185.99 |
| zone | AHD | 13.39 | 0.7646 | 0.24672 | 493.76 | cpu | 1883.53 |
| zone | Menon / DDFAPD | 14.50 | 0.7974 | 0.24173 | 136.86 | cpu | 522.07 |
| zone | Menon / 无修正 | 14.04 | 0.7773 | 0.25681 | 76.72 | cpu | 292.66 |
| zone | OpenCV Edge-Aware / 16-bit | 9.49 | 0.2983 | 0.40954 | 16.91 | cpu | 64.50 |
| zone | OpenCV VNG / 8-bit | 11.48 | 0.5745 | 0.33309 | 17.51 | cpu | 66.78 |
| zone | Tiny U-Net (procedural) | 10.10 | 0.4208 | 0.36561 | 244.30 | cpu | 931.93 |
| color | Bilinear | 30.34 | 0.9744 | 0.04148 | 22.15 | cpu | 84.51 |
| color | Malvar–He–Cutler | 27.18 | 0.9268 | 0.05078 | 20.18 | cpu | 76.97 |
| color | Hamilton–Adams | 27.85 | 0.9431 | 0.04887 | 28.96 | cpu | 110.47 |
| color | AHD | 27.88 | 0.9425 | 0.04898 | 268.75 | cpu | 1025.19 |
| color | Menon / DDFAPD | 27.70 | 0.9373 | 0.04892 | 144.56 | cpu | 551.45 |
| color | Menon / 无修正 | 27.78 | 0.9413 | 0.04857 | 82.63 | cpu | 315.22 |
| color | OpenCV Edge-Aware / 16-bit | 30.53 | 0.9764 | 0.03896 | 15.79 | cpu | 60.25 |
| color | OpenCV VNG / 8-bit | 31.96 | 0.9730 | 0.03208 | 17.52 | cpu | 66.84 |
| color | Tiny U-Net (procedural) | 28.69 | 0.9491 | 0.04683 | 250.27 | cpu | 954.71 |
| text | Bilinear | 20.10 | 0.8873 | 0.10245 | 23.78 | cpu | 90.72 |
| text | Malvar–He–Cutler | 24.37 | 0.9289 | 0.06385 | 19.21 | cpu | 73.29 |
| text | Hamilton–Adams | 26.08 | 0.9739 | 0.05046 | 31.09 | cpu | 118.58 |
| text | AHD | 30.53 | 0.9899 | 0.02792 | 249.17 | cpu | 950.52 |
| text | Menon / DDFAPD | 29.47 | 0.9860 | 0.03516 | 169.15 | cpu | 645.26 |
| text | Menon / 无修正 | 28.09 | 0.9815 | 0.04308 | 83.18 | cpu | 317.32 |
| text | OpenCV Edge-Aware / 16-bit | 20.04 | 0.8930 | 0.11447 | 16.45 | cpu | 62.76 |
| text | OpenCV VNG / 8-bit | 23.65 | 0.9550 | 0.07273 | 17.69 | cpu | 67.50 |
| text | Tiny U-Net (procedural) | 22.57 | 0.9022 | 0.07739 | 287.32 | cpu | 1096.05 |
