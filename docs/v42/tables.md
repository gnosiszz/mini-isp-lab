# V4.2 实验数据表

每幅、每相位、每种子先评分，再等权平均。PSNR 峰值 1，去边 12 px。

## development / clean

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 39.60857 | 0.0143199 |
| LR-VNG | 38.88830 | 0.0158139 |
| V4 | 39.92373 | 0.0132578 |
| V4.1-auto | 39.92373 | 0.0132578 |
| V4.2-auto | 39.92373 | 0.0132578 |
| V4.2-known | 39.92373 | 0.0132578 |
| V4.2-no-chroma | 39.92373 | 0.0132578 |
| V4.2-strength-0.25 | 39.92373 | 0.0132578 |
| V4.2-strength-0.5 | 39.92373 | 0.0132578 |
| V4.2-strength-0.75 | 39.92373 | 0.0132578 |

## development / gaussian

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 35.91991 | 0.0169402 |
| LR-VNG | 35.89509 | 0.0175537 |
| V4 | 36.58234 | 0.0150747 |
| V4.1-auto | 36.85338 | 0.0152213 |
| V4.2-auto | 36.86601 | 0.0149724 |
| V4.2-known | 36.90222 | 0.0150022 |
| V4.2-no-chroma | 37.02797 | 0.0156829 |
| V4.2-strength-0.25 | 36.67247 | 0.0150140 |
| V4.2-strength-0.5 | 36.75067 | 0.0149762 |
| V4.2-strength-0.75 | 36.81559 | 0.0149621 |

## development / shot_read_wb

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 35.76394 | 0.0176727 |
| LR-VNG | 35.65506 | 0.0180856 |
| V4 | 36.25133 | 0.0156051 |
| V4.1-auto | 36.30281 | 0.0156360 |
| V4.2-auto | 36.31120 | 0.0156040 |
| V4.2-known | 36.48639 | 0.0153373 |
| V4.2-no-chroma | 36.33615 | 0.0157338 |
| V4.2-strength-0.25 | 36.26964 | 0.0155988 |
| V4.2-strength-0.5 | 36.28577 | 0.0155964 |
| V4.2-strength-0.75 | 36.29964 | 0.0155982 |

## holdout / clean

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 41.28621 | 0.0123812 |
| LR-VNG | 40.82063 | 0.0136459 |
| V4 | 42.11624 | 0.0109877 |
| V4.1-auto | 42.11624 | 0.0109877 |
| V4.2-auto | 42.11624 | 0.0109877 |
| V4.2-known | 42.11624 | 0.0109877 |

## holdout / gaussian

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 36.64696 | 0.0152924 |
| LR-VNG | 36.78098 | 0.0156818 |
| V4 | 37.63074 | 0.0131909 |
| V4.1-auto | 37.77357 | 0.0132361 |
| V4.2-auto | 37.79878 | 0.0131675 |
| V4.2-known | 37.95126 | 0.0131395 |

## holdout / shot_read_wb

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 36.65754 | 0.0158850 |
| LR-VNG | 36.70567 | 0.0161092 |
| V4 | 37.58640 | 0.0136784 |
| V4.1-auto | 37.60227 | 0.0136838 |
| V4.2-auto | 37.60570 | 0.0136813 |
| V4.2-known | 37.79869 | 0.0134710 |

## stress / clean

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 56.89680 | 0.0478028 |
| LR-VNG | 57.93707 | 0.0486348 |
| V4 | 57.18505 | 0.0609994 |
| V4.1-auto | 57.18505 | 0.0609994 |
| V4.2-auto | 57.18505 | 0.0609994 |
| V4.2-known | 57.18505 | 0.0609994 |

## stress / gaussian

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 33.78351 | 0.0523846 |
| LR-VNG | 34.76543 | 0.0523928 |
| V4 | 33.51005 | 0.0639645 |
| V4.1-auto | 34.42439 | 0.0643186 |
| V4.2-auto | 34.62566 | 0.0640185 |
| V4.2-known | 34.75755 | 0.0641103 |

## stress / shot_read_wb

| 方法 | PSNR ↑ | 色差 RMSE ↓ |
|---|---:|---:|
| LR-AHD | 33.50180 | 0.0536440 |
| LR-VNG | 34.45724 | 0.0531697 |
| V4 | 33.34281 | 0.0646641 |
| V4.1-auto | 33.69902 | 0.0649690 |
| V4.2-auto | 33.77531 | 0.0646976 |
| V4.2-known | 34.53985 | 0.0647093 |

## 逐场景结果

| 集合 | 场景 | 噪声 | 方法 | PSNR | 色差 |
|---|---|---|---|---:|---:|
| development | hubble_deep_field | clean | V4 | 37.20633 | 0.0148087 |
| development | hubble_deep_field | clean | V4.1-auto | 37.20633 | 0.0148087 |
| development | hubble_deep_field | clean | V4.2-auto | 37.20633 | 0.0148087 |
| development | hubble_deep_field | clean | V4.2-known | 37.20633 | 0.0148087 |
| development | hubble_deep_field | gaussian | V4 | 35.95758 | 0.0151177 |
| development | hubble_deep_field | gaussian | V4.1-auto | 36.21997 | 0.0152705 |
| development | hubble_deep_field | gaussian | V4.2-auto | 36.27381 | 0.0153148 |
| development | hubble_deep_field | gaussian | V4.2-known | 36.34716 | 0.0154455 |
| development | hubble_deep_field | shot_read_wb | V4 | 36.74002 | 0.0150157 |
| development | hubble_deep_field | shot_read_wb | V4.1-auto | 36.81885 | 0.0150531 |
| development | hubble_deep_field | shot_read_wb | V4.2-auto | 36.83232 | 0.0150649 |
| development | hubble_deep_field | shot_read_wb | V4.2-known | 36.85033 | 0.0150959 |
| development | immunohistochemistry | clean | V4 | 38.42812 | 0.0127921 |
| development | immunohistochemistry | clean | V4.1-auto | 38.42812 | 0.0127921 |
| development | immunohistochemistry | clean | V4.2-auto | 38.42812 | 0.0127921 |
| development | immunohistochemistry | clean | V4.2-known | 38.42812 | 0.0127921 |
| development | immunohistochemistry | gaussian | V4 | 36.40797 | 0.0140839 |
| development | immunohistochemistry | gaussian | V4.1-auto | 36.40797 | 0.0140839 |
| development | immunohistochemistry | gaussian | V4.2-auto | 36.40797 | 0.0140839 |
| development | immunohistochemistry | gaussian | V4.2-known | 36.41591 | 0.0140848 |
| development | immunohistochemistry | shot_read_wb | V4 | 34.41459 | 0.0152905 |
| development | immunohistochemistry | shot_read_wb | V4.1-auto | 34.41459 | 0.0152905 |
| development | immunohistochemistry | shot_read_wb | V4.2-auto | 34.41459 | 0.0152905 |
| development | immunohistochemistry | shot_read_wb | V4.2-known | 34.45313 | 0.0153283 |
| development | retina | clean | V4 | 51.77669 | 0.0030655 |
| development | retina | clean | V4.1-auto | 51.77669 | 0.0030655 |
| development | retina | clean | V4.2-auto | 51.77669 | 0.0030655 |
| development | retina | clean | V4.2-known | 51.77669 | 0.0030655 |
| development | retina | gaussian | V4 | 41.20940 | 0.0083120 |
| development | retina | gaussian | V4.1-auto | 41.90369 | 0.0085789 |
| development | retina | gaussian | V4.2-auto | 41.85262 | 0.0075835 |
| development | retina | gaussian | V4.2-known | 41.87625 | 0.0075661 |
| development | retina | shot_read_wb | V4 | 40.17934 | 0.0101356 |
| development | retina | shot_read_wb | V4.1-auto | 40.17934 | 0.0101356 |
| development | retina | shot_read_wb | V4.2-auto | 40.17934 | 0.0101356 |
| development | retina | shot_read_wb | V4.2-known | 40.90865 | 0.0087088 |
| development | rocket | clean | V4 | 38.70130 | 0.0120124 |
| development | rocket | clean | V4.1-auto | 38.70130 | 0.0120124 |
| development | rocket | clean | V4.2-auto | 38.70130 | 0.0120124 |
| development | rocket | clean | V4.2-known | 38.70130 | 0.0120124 |
| development | rocket | gaussian | V4 | 36.62429 | 0.0133548 |
| development | rocket | gaussian | V4.1-auto | 37.02282 | 0.0136679 |
| development | rocket | gaussian | V4.2-auto | 37.08321 | 0.0133750 |
| development | rocket | gaussian | V4.2-known | 37.11075 | 0.0133996 |
| development | rocket | shot_read_wb | V4 | 37.23695 | 0.0130387 |
| development | rocket | shot_read_wb | V4.1-auto | 37.41553 | 0.0131555 |
| development | rocket | shot_read_wb | V4.2-auto | 37.44401 | 0.0129839 |
| development | rocket | shot_read_wb | V4.2-known | 37.51067 | 0.0130097 |
| development | stereo_motorcycle | clean | V4 | 33.50621 | 0.0236101 |
| development | stereo_motorcycle | clean | V4.1-auto | 33.50621 | 0.0236101 |
| development | stereo_motorcycle | clean | V4.2-auto | 33.50621 | 0.0236101 |
| development | stereo_motorcycle | clean | V4.2-known | 33.50621 | 0.0236101 |
| development | stereo_motorcycle | gaussian | V4 | 32.71245 | 0.0245051 |
| development | stereo_motorcycle | gaussian | V4.1-auto | 32.71245 | 0.0245051 |
| development | stereo_motorcycle | gaussian | V4.2-auto | 32.71245 | 0.0245051 |
| development | stereo_motorcycle | gaussian | V4.2-known | 32.76102 | 0.0245148 |
| development | stereo_motorcycle | shot_read_wb | V4 | 32.68574 | 0.0245452 |
| development | stereo_motorcycle | shot_read_wb | V4.1-auto | 32.68574 | 0.0245452 |
| development | stereo_motorcycle | shot_read_wb | V4.2-auto | 32.68574 | 0.0245452 |
| development | stereo_motorcycle | shot_read_wb | V4.2-known | 32.70917 | 0.0245437 |
| holdout | bike_right_center | clean | V4 | 35.29793 | 0.0188177 |
| holdout | bike_right_center | clean | V4.1-auto | 35.29793 | 0.0188177 |
| holdout | bike_right_center | clean | V4.2-auto | 35.29793 | 0.0188177 |
| holdout | bike_right_center | clean | V4.2-known | 35.29793 | 0.0188177 |
| holdout | bike_right_center | gaussian | V4 | 34.18659 | 0.0198743 |
| holdout | bike_right_center | gaussian | V4.1-auto | 34.19337 | 0.0198803 |
| holdout | bike_right_center | gaussian | V4.2-auto | 34.19379 | 0.0198750 |
| holdout | bike_right_center | gaussian | V4.2-known | 34.26523 | 0.0198770 |
| holdout | bike_right_center | shot_read_wb | V4 | 34.08782 | 0.0198723 |
| holdout | bike_right_center | shot_read_wb | V4.1-auto | 34.08782 | 0.0198723 |
| holdout | bike_right_center | shot_read_wb | V4.2-auto | 34.08782 | 0.0198723 |
| holdout | bike_right_center | shot_read_wb | V4.2-known | 34.14452 | 0.0198678 |
| holdout | ihc_corner | clean | V4 | 39.59168 | 0.0110015 |
| holdout | ihc_corner | clean | V4.1-auto | 39.59168 | 0.0110015 |
| holdout | ihc_corner | clean | V4.2-auto | 39.59168 | 0.0110015 |
| holdout | ihc_corner | clean | V4.2-known | 39.59168 | 0.0110015 |
| holdout | ihc_corner | gaussian | V4 | 37.14210 | 0.0128174 |
| holdout | ihc_corner | gaussian | V4.1-auto | 37.14210 | 0.0128174 |
| holdout | ihc_corner | gaussian | V4.2-auto | 37.14210 | 0.0128174 |
| holdout | ihc_corner | gaussian | V4.2-known | 37.15544 | 0.0128330 |
| holdout | ihc_corner | shot_read_wb | V4 | 36.69572 | 0.0131887 |
| holdout | ihc_corner | shot_read_wb | V4.1-auto | 36.69572 | 0.0131887 |
| holdout | ihc_corner | shot_read_wb | V4.2-auto | 36.69572 | 0.0131887 |
| holdout | ihc_corner | shot_read_wb | V4.2-known | 36.70256 | 0.0132287 |
| holdout | retina_corner | clean | V4 | 51.45911 | 0.0031438 |
| holdout | retina_corner | clean | V4.1-auto | 51.45911 | 0.0031438 |
| holdout | retina_corner | clean | V4.2-auto | 51.45911 | 0.0031438 |
| holdout | retina_corner | clean | V4.2-known | 51.45911 | 0.0031438 |
| holdout | retina_corner | gaussian | V4 | 41.56354 | 0.0068808 |
| holdout | retina_corner | gaussian | V4.1-auto | 41.98524 | 0.0070106 |
| holdout | retina_corner | gaussian | V4.2-auto | 42.06045 | 0.0068101 |
| holdout | retina_corner | gaussian | V4.2-known | 42.43311 | 0.0067087 |
| holdout | retina_corner | shot_read_wb | V4 | 41.97566 | 0.0079743 |
| holdout | retina_corner | shot_read_wb | V4.1-auto | 42.02328 | 0.0079903 |
| holdout | retina_corner | shot_read_wb | V4.2-auto | 42.03357 | 0.0079830 |
| holdout | retina_corner | shot_read_wb | V4.2-known | 42.54899 | 0.0073165 |
| stress | colored_fabric | clean | V4 | 15.75309 | 0.2305132 |
| stress | colored_fabric | clean | V4.1-auto | 15.75309 | 0.2305132 |
| stress | colored_fabric | clean | V4.2-auto | 15.75309 | 0.2305132 |
| stress | colored_fabric | clean | V4.2-known | 15.75309 | 0.2305132 |
| stress | colored_fabric | gaussian | V4 | 15.73663 | 0.2305600 |
| stress | colored_fabric | gaussian | V4.1-auto | 15.73663 | 0.2305600 |
| stress | colored_fabric | gaussian | V4.2-auto | 15.73663 | 0.2305600 |
| stress | colored_fabric | gaussian | V4.2-known | 15.73692 | 0.2305552 |
| stress | colored_fabric | shot_read_wb | V4 | 15.71744 | 0.2304440 |
| stress | colored_fabric | shot_read_wb | V4.1-auto | 15.71744 | 0.2304440 |
| stress | colored_fabric | shot_read_wb | V4.2-auto | 15.71744 | 0.2304440 |
| stress | colored_fabric | shot_read_wb | V4.2-known | 15.71954 | 0.2304106 |
| stress | dark_bright_edge | clean | V4 | 39.25060 | 0.0133077 |
| stress | dark_bright_edge | clean | V4.1-auto | 39.25060 | 0.0133077 |
| stress | dark_bright_edge | clean | V4.2-auto | 39.25060 | 0.0133077 |
| stress | dark_bright_edge | clean | V4.2-known | 39.25060 | 0.0133077 |
| stress | dark_bright_edge | gaussian | V4 | 37.12638 | 0.0147564 |
| stress | dark_bright_edge | gaussian | V4.1-auto | 37.55072 | 0.0150310 |
| stress | dark_bright_edge | gaussian | V4.2-auto | 37.58930 | 0.0146532 |
| stress | dark_bright_edge | gaussian | V4.2-known | 37.62340 | 0.0146720 |
| stress | dark_bright_edge | shot_read_wb | V4 | 35.34734 | 0.0160349 |
| stress | dark_bright_edge | shot_read_wb | V4.1-auto | 35.41832 | 0.0160844 |
| stress | dark_bright_edge | shot_read_wb | V4.2-auto | 35.42788 | 0.0160041 |
| stress | dark_bright_edge | shot_read_wb | V4.2-known | 36.00295 | 0.0159090 |
| stress | flat | clean | V4 | 97.27412 | 0.0000243 |
| stress | flat | clean | V4.1-auto | 97.27412 | 0.0000243 |
| stress | flat | clean | V4.2-auto | 97.27412 | 0.0000243 |
| stress | flat | clean | V4.2-known | 97.27412 | 0.0000243 |
| stress | flat | gaussian | V4 | 40.93367 | 0.0059714 |
| stress | flat | gaussian | V4.1-auto | 42.25923 | 0.0067151 |
| stress | flat | gaussian | V4.2-auto | 42.50064 | 0.0059243 |
| stress | flat | gaussian | V4.2-known | 42.62576 | 0.0059933 |
| stress | flat | shot_read_wb | V4 | 36.55818 | 0.0091274 |
| stress | flat | shot_read_wb | V4.1-auto | 37.91204 | 0.0102978 |
| stress | flat | shot_read_wb | V4.2-auto | 38.20761 | 0.0092921 |
| stress | flat | shot_read_wb | V4.2-known | 38.43555 | 0.0095291 |
| stress | shadow_texture | clean | V4 | 76.46238 | 0.0001525 |
| stress | shadow_texture | clean | V4.1-auto | 76.46238 | 0.0001525 |
| stress | shadow_texture | clean | V4.2-auto | 76.46238 | 0.0001525 |
| stress | shadow_texture | clean | V4.2-known | 76.46238 | 0.0001525 |
| stress | shadow_texture | gaussian | V4 | 40.24354 | 0.0045703 |
| stress | shadow_texture | gaussian | V4.1-auto | 42.15096 | 0.0049683 |
| stress | shadow_texture | gaussian | V4.2-auto | 42.67608 | 0.0049366 |
| stress | shadow_texture | gaussian | V4.2-known | 43.04412 | 0.0052205 |
| stress | shadow_texture | shot_read_wb | V4 | 45.74829 | 0.0030500 |
| stress | shadow_texture | shot_read_wb | V4.1-auto | 45.74829 | 0.0030500 |
| stress | shadow_texture | shot_read_wb | V4.2-auto | 45.74829 | 0.0030500 |
| stress | shadow_texture | shot_read_wb | V4.2-known | 48.00134 | 0.0029883 |
