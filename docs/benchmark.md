# Results across datasets

All numbers are read from the result tables of each run (no manual editing). Held-out **evaluation** pixels only; target coverage 0.95.

## Classification accuracy (baseline models)

| Dataset | Scene | Bands | Classes | AlexNet | GFNet | ViT |
|---|---|---|---|---|---|---|
| [Hisar-3](datasets/hisar-3.md) | 1733×2647 | 4 | 8 | 0.782 | 0.903 | 0.904 |
| [Planet Hisar](datasets/planet-hisar.md) | 1733×2647 | 4 | 8 | 0.764 | 0.898 | 0.902 |
| [372-Band Hyperspectral](datasets/372-band.md) | 1101×566 | 372 | 13 | 0.501 | 0.821 | 0.896 |
| [6-Band Multispectral](datasets/6-band.md) | 330×307 | 6 | 7 | 0.735 | 0.832 | 0.838 |
| [Achla Multi-Temporal SAR](datasets/achla-sar.md) | 964×1028 | 32 | 12 | 0.743 | 0.798 | 0.798 |
| [DIAS (65 bands)](datasets/dias.md) | 512×512 | 65 | 8 | 0.810 | 0.932 | 0.936 |
| [ETM 108 Multispectral](datasets/etm-108.md) | 330×307 | 108 | 7 | 0.739 | 0.862 | 0.852 |
| [Hissar-25](datasets/hissar-25.md) | 722×1014 | 4 | 8 | 0.783 | 0.857 | 0.815 |
| [Indian Pines](datasets/indian-pines.md) | 145×145 | 220 | 16 | 0.403 | 0.688 | 0.646 |
| [Pavia Centre](datasets/pavia-centre.md) | 1096×715 | 102 | 9 | 0.972 | 0.989 | 0.990 |
| [Pavia University](datasets/pavia-university.md) | 610×340 | 103 | 9 | 0.808 | 0.951 | 0.958 |

## Conformal prediction: empirical coverage / average set size

| Dataset | Method | AlexNet | GFNet | ViT |
|---|---|---|---|---|
| [Hisar-3](datasets/hisar-3.md) | Split CP | 0.947 / 2.04 | 0.946 / 1.20 | 0.949 / 1.16 |
| [Hisar-3](datasets/hisar-3.md) | RAPS | 0.950 / 2.15 | 0.947 / 1.23 | 0.950 / 1.20 |
| [Hisar-3](datasets/hisar-3.md) | Class-conditional CP | 0.946 / 2.62 | 0.946 / 1.83 | 0.948 / 2.53 |
| [Planet Hisar](datasets/planet-hisar.md) | Split CP | 0.956 / 4.36 | 0.947 / 1.16 | 0.950 / 1.35 |
| [Planet Hisar](datasets/planet-hisar.md) | RAPS | 0.957 / 4.07 | 0.946 / 1.17 | 0.952 / 1.53 |
| [Planet Hisar](datasets/planet-hisar.md) | Class-conditional CP | 0.953 / 3.37 | 0.941 / 1.53 | 0.953 / 2.88 |
| [372-Band Hyperspectral](datasets/372-band.md) | Split CP | 0.980 / 4.31 | 0.949 / 6.71 | 0.932 / 1.31 |
| [372-Band Hyperspectral](datasets/372-band.md) | RAPS | 0.964 / 5.45 | 0.946 / 6.99 | 0.922 / 1.33 |
| [372-Band Hyperspectral](datasets/372-band.md) | Class-conditional CP | 0.815 / 3.15 | 0.934 / 2.45 | 0.896 / 3.54 |
| [6-Band Multispectral](datasets/6-band.md) | Split CP | 0.970 / 3.05 | 0.958 / 2.61 | 0.954 / 3.55 |
| [6-Band Multispectral](datasets/6-band.md) | RAPS | 0.933 / 3.06 | 0.966 / 3.75 | 0.968 / 3.67 |
| [6-Band Multispectral](datasets/6-band.md) | Class-conditional CP | 0.944 / 2.80 | 0.962 / 3.42 | 0.970 / 3.52 |
| [Achla Multi-Temporal SAR](datasets/achla-sar.md) | Split CP | 0.966 / 3.73 | 0.976 / 3.73 | 0.955 / 8.56 |
| [Achla Multi-Temporal SAR](datasets/achla-sar.md) | RAPS | 0.948 / 3.48 | 0.962 / 8.14 | 0.983 / 9.75 |
| [Achla Multi-Temporal SAR](datasets/achla-sar.md) | Class-conditional CP | 0.919 / 3.93 | 0.935 / 5.87 | 0.929 / 5.88 |
| [DIAS (65 bands)](datasets/dias.md) | Split CP | – / – | – / – | – / – |
| [DIAS (65 bands)](datasets/dias.md) | RAPS | – / – | – / – | – / – |
| [DIAS (65 bands)](datasets/dias.md) | Class-conditional CP | – / – | – / – | – / – |
| [ETM 108 Multispectral](datasets/etm-108.md) | Split CP | 0.949 / 2.83 | 0.975 / 2.20 | 0.970 / 5.02 |
| [ETM 108 Multispectral](datasets/etm-108.md) | RAPS | 0.945 / 3.39 | 0.959 / 1.69 | 0.965 / 4.58 |
| [ETM 108 Multispectral](datasets/etm-108.md) | Class-conditional CP | 0.942 / 3.41 | 0.947 / 3.44 | 0.959 / 4.09 |
| [Hissar-25](datasets/hissar-25.md) | Split CP | 0.919 / 2.50 | 0.948 / 1.90 | 0.938 / 1.55 |
| [Hissar-25](datasets/hissar-25.md) | RAPS | 0.922 / 2.36 | 0.941 / 1.94 | 0.938 / 1.65 |
| [Hissar-25](datasets/hissar-25.md) | Class-conditional CP | 0.907 / 2.73 | 0.945 / 3.72 | 0.913 / 1.66 |
| [Indian Pines](datasets/indian-pines.md) | Split CP | 0.947 / 6.92 | 0.957 / 12.42 | 0.955 / 9.41 |
| [Indian Pines](datasets/indian-pines.md) | RAPS | 0.967 / 8.02 | 0.954 / 12.77 | 0.976 / 10.30 |
| [Indian Pines](datasets/indian-pines.md) | Class-conditional CP | 0.885 / 8.81 | 0.960 / 8.29 | 0.943 / 8.73 |
| [Pavia Centre](datasets/pavia-centre.md) | Split CP | 0.930 / 0.94 | 0.925 / 0.94 | 0.952 / 0.96 |
| [Pavia Centre](datasets/pavia-centre.md) | RAPS | 0.935 / 0.99 | 0.939 / 0.96 | 0.943 / 0.96 |
| [Pavia Centre](datasets/pavia-centre.md) | Class-conditional CP | 0.932 / 0.99 | 0.930 / 0.94 | 0.932 / 0.94 |
| [Pavia University](datasets/pavia-university.md) | Split CP | 0.919 / 1.45 | 0.913 / 0.96 | 0.906 / 0.94 |
| [Pavia University](datasets/pavia-university.md) | RAPS | 0.919 / 1.38 | 0.913 / 1.00 | 0.932 / 1.02 |
| [Pavia University](datasets/pavia-university.md) | Class-conditional CP | 0.919 / 1.48 | 0.922 / 0.99 | 0.932 / 1.55 |

!!! note "Reading coverage"
    The guarantee P(y ∈ set) ≥ 0.95 assumes calibration and evaluation pixels are exchangeable. Under the spatial block split they come from different blocks, so a small shortfall below 0.95 on a scene with strong spatial structure is a genuine finding, not a bug.
