| Engine | Version | Dataset | Pages | P@0.5 | R@0.5 | F1@0.5 | F1@0.75 | Word acc | CER (matched) | Order τ | s/page |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tesseract | 5.5.3 | funsd/test | 50 | 0.555 | 0.456 | 0.501 | 0.095 | 0.341 | 0.107 | 0.967 | 0.46 |
| rapidocr | 3.10.0 | funsd/test | 50 | 0.731 | 0.681 | 0.705 | 0.154 | 0.614 | 0.029 | 0.979 | 1.19 |
| doctr | 1.2.0 | funsd/test | 50 | 0.851 | 0.819 | 0.835 | 0.368 | 0.702 | 0.044 | 0.996 | 3.28 |
| doctr-poly | 1.2.0 | funsd/test | 50 | 0.886 | 0.852 | 0.868 | 0.462 | 0.713 | 0.055 | 0.996 | 12.17 |
| easyocr | 1.7.2 | funsd/test | 50 | 0.859 | 0.615 | 0.717 | 0.293 | 0.298 | 0.214 | 0.968 | 2.18 |
| paddleocr | 3.8.0 | funsd/test | 50 | 0.763 | 0.714 | 0.738 | 0.151 | 0.637 | 0.034 | 0.981 | 9.08 |

Robustness (same pages rotated or sheared; ground truth moved by the same matrix):

| Engine | F1@0.5 original | rotate+3 | rotate-3 | shear+3 | Worst Δ |
|---|---|---|---|---|---|
| tesseract | 0.501 | 0.502 | 0.473 | 0.502 | -0.028 |
| rapidocr | 0.705 | 0.634 | 0.650 | 0.699 | -0.071 |
| doctr | 0.835 | 0.739 | 0.750 | 0.827 | -0.095 |
| doctr-poly | 0.868 | 0.846 | 0.846 | 0.861 | -0.023 |
| easyocr | 0.717 | 0.672 | 0.674 | 0.711 | -0.045 |
| paddleocr | 0.738 | 0.725 | 0.722 | 0.731 | -0.016 |

- funsd: FUNSD forms, word boxes. FUNSD terms of use: non-commercial, research and educational purposes only (https://guillaumejaume.github.io/FUNSD/work/).
