# Tablas Estadísticas Definitivas — Fase 4 ($N = 5$ semillas)

Significancia frente al baseline respectivo (`cuda`: `baseline_fp32`; `cpu`: `baseline_fp32_cpu`): `***` $p < 0{,}001$, `**` $p < 0{,}01$, `*` $p < 0{,}05$, `n.s.` no significativo.

## 1. Escenario GPU CUDA (NVIDIA GeForce GTX 1650)

| Tratamiento | Top-1 Acc (%) | Disco (MB) | GFLOPs | Latencia (ms/img) | Energía (J / 1000 inf) | Δ% Energía | p-valor (E) | $N^*$ (medias) | Pareto 2D | Pareto 3D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_fp32` | 93.99 ± 0.23 | 42.70 | 1.111 | 0.692 ± 0.006 | 45.12 ± 2.95 | +0.0% | — | 0 | **Sí** | **Sí** |
| `prune_unstructured_l1_30` | 93.89 ± 0.14 | 42.70 | 1.111 | 0.694 ± 0.006 | 44.65 ± 2.70 | -1.0% | 0.06741 (n.s.) | 1.91e+08 | **Sí** | **Sí** |
| `prune_unstructured_l1_50` | 93.83 ± 0.18 | 42.70 | 1.111 | 0.706 ± 0.014 | 45.45 ± 2.21 | +0.9% | 0.62500 (n.s.) | ∞ | No | No |
| `prune_structured_l2_30` | 93.43 ± 0.21 | 20.93 | 0.547 | 0.565 ± 0.005 | 34.29 ± 1.72 | -23.8% | 0.00058 (***) | 7.21e+06 | **Sí** | **Sí** |
| `prune_structured_l2_50` | 92.98 ± 0.13 | 10.73 | 0.279 | 0.440 ± 0.005 | 23.65 ± 1.10 | -47.5% | 0.00004 (***) | 2.41e+06 | **Sí** | **Sí** |
| `quant_fp16` | 93.99 ± 0.23 | 21.37 | 1.111 | 2.380 ± 0.005 | 131.43 ± 8.73 | +192.1% | 0.00002 (***) | ∞ | **Sí** | **Sí** |
| `hybrid_prune50_fp16` | 92.97 ± 0.17 | 5.38 | 0.279 | 0.885 ± 0.004 | 52.80 ± 2.72 | +17.2% | 0.06250 (n.s.) | ∞ | No | No |

## 2. Escenario CPU / Edge (AMD Ryzen 5 5600H)

| Tratamiento | Top-1 Acc (%) | Disco (MB) | GFLOPs | Latencia (ms/img) | Energía (J / 1000 inf) | Δ% Energía | p-valor (E) | $N^*$ (medias) | Pareto 2D | Pareto 3D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_fp32_cpu` | 93.99 ± 0.23 | 42.70 | 1.111 | 5.838 ± 0.437 | 269.94 ± 9.61 | +0.0% | — | 0 | **Sí** | **Sí** |
| `quant_int8_dynamic` | 93.99 ± 0.24 | 42.69 | 1.111 | 5.939 ± 0.408 | 273.50 ± 9.12 | +1.3% | 0.19782 (n.s.) | ∞ | No | No |
| `quant_int8_static` | 93.34 ± 0.43 | 10.78 | 1.111 | 1.975 ± 0.189 | 89.54 ± 4.34 | -66.8% | 0.00000 (***) | 1.235 | **Sí** | **Sí** |
| `hybrid_prune30_int8_static` | 92.76 ± 0.30 | 5.32 | 0.547 | 1.228 ± 0.073 | 52.64 ± 3.50 | -80.5% | 0.00000 (***) | 3.60e+05 | **Sí** | **Sí** |
| `hybrid_prune50_int8_static` | 92.08 ± 0.30 | 2.75 | 0.279 | 0.790 ± 0.036 | 29.63 ± 1.98 | -89.0% | 0.00000 (***) | 2.16e+05 | **Sí** | **Sí** |

## 3. Contrastes de Hipótesis Pareados (Shapiro-Wilk, t-Student y Wilcoxon)

| Escenario | Tratamiento | Métrica | Diff ($\mu \pm \sigma$) | Shapiro $p$ | t-pareado $p$ | Wilcoxon $p$ | Test recomendado | Resultado |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cuda` | `prune_unstructured_l1_30` | `top1_accuracy` | -0.102 ± 0.108 | 0.3110 | 0.10338 | 0.12500 | `paired_t` | 0.10338 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_30` | `latency_ms_per_sample` | +0.001 ± 0.003 | 0.9447 | 0.42078 | 0.43750 | `paired_t` | 0.42078 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_30` | `energy_per_1000_inferences_j` | -0.461 ± 0.414 | 0.1445 | 0.06741 | 0.12500 | `paired_t` | 0.06741 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_30` | `inference_co2e_g` | -0.000 ± 0.000 | 0.1445 | 0.06741 | 0.12500 | `paired_t` | 0.06741 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_50` | `top1_accuracy` | -0.160 ± 0.182 | 0.8418 | 0.12127 | 0.18750 | `paired_t` | 0.12127 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_50` | `latency_ms_per_sample` | +0.013 ± 0.009 | 0.0208 | 0.03029 | 0.06250 | `wilcoxon` | 0.06250 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_50` | `energy_per_1000_inferences_j` | +0.337 ± 2.453 | 0.0215 | 0.77390 | 0.62500 | `wilcoxon` | 0.62500 (`n.s.`) |
| `cuda` | `prune_unstructured_l1_50` | `inference_co2e_g` | +0.000 ± 0.001 | 0.0215 | 0.77390 | 0.62500 | `wilcoxon` | 0.62500 (`n.s.`) |
| `cuda` | `prune_structured_l2_30` | `top1_accuracy` | -0.562 ± 0.239 | 0.5565 | 0.00624 | 0.06250 | `paired_t` | 0.00624 (`**`) |
| `cuda` | `prune_structured_l2_30` | `latency_ms_per_sample` | -0.127 ± 0.002 | 0.3272 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cuda` | `prune_structured_l2_30` | `energy_per_1000_inferences_j` | -10.825 ± 2.441 | 0.1003 | 0.00058 | 0.06250 | `paired_t` | 0.00058 (`***`) |
| `cuda` | `prune_structured_l2_30` | `inference_co2e_g` | -0.005 ± 0.001 | 0.1003 | 0.00058 | 0.06250 | `paired_t` | 0.00058 (`***`) |
| `cuda` | `prune_structured_l2_50` | `top1_accuracy` | -1.016 ± 0.210 | 0.3112 | 0.00042 | 0.06250 | `paired_t` | 0.00042 (`***`) |
| `cuda` | `prune_structured_l2_50` | `latency_ms_per_sample` | -0.252 ± 0.002 | 0.3739 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cuda` | `prune_structured_l2_50` | `energy_per_1000_inferences_j` | -21.470 ± 2.381 | 0.1143 | 0.00004 | 0.06250 | `paired_t` | 0.00004 (`***`) |
| `cuda` | `prune_structured_l2_50` | `inference_co2e_g` | -0.009 ± 0.001 | 0.1143 | 0.00004 | 0.06250 | `paired_t` | 0.00004 (`***`) |
| `cuda` | `quant_fp16` | `top1_accuracy` | +0.002 ± 0.004 | 0.0001 | 0.37390 | 1.00000 | `wilcoxon` | 1.00000 (`n.s.`) |
| `cuda` | `quant_fp16` | `latency_ms_per_sample` | +1.687 ± 0.009 | 0.2625 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cuda` | `quant_fp16` | `energy_per_1000_inferences_j` | +86.315 ± 8.525 | 0.4299 | 0.00002 | 0.06250 | `paired_t` | 0.00002 (`***`) |
| `cuda` | `quant_fp16` | `inference_co2e_g` | +0.036 ± 0.004 | 0.4299 | 0.00002 | 0.06250 | `paired_t` | 0.00002 (`***`) |
| `cuda` | `hybrid_prune50_fp16` | `top1_accuracy` | -1.026 ± 0.358 | 0.9886 | 0.00305 | 0.06250 | `paired_t` | 0.00305 (`**`) |
| `cuda` | `hybrid_prune50_fp16` | `latency_ms_per_sample` | +0.192 ± 0.003 | 0.2961 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cuda` | `hybrid_prune50_fp16` | `energy_per_1000_inferences_j` | +7.683 ± 2.555 | 0.0030 | 0.00255 | 0.06250 | `wilcoxon` | 0.06250 (`n.s.`) |
| `cuda` | `hybrid_prune50_fp16` | `inference_co2e_g` | +0.003 ± 0.001 | 0.0030 | 0.00255 | 0.06250 | `wilcoxon` | 0.06250 (`n.s.`) |
| `cpu` | `quant_int8_dynamic` | `top1_accuracy` | -0.002 ± 0.008 | 0.3140 | 0.62131 | 1.00000 | `paired_t` | 0.62131 (`n.s.`) |
| `cpu` | `quant_int8_dynamic` | `latency_ms_per_sample` | +0.102 ± 0.111 | 0.6901 | 0.10994 | 0.12500 | `paired_t` | 0.10994 (`n.s.`) |
| `cpu` | `quant_int8_dynamic` | `energy_per_1000_inferences_j` | +3.556 ± 5.155 | 0.1865 | 0.19782 | 0.31250 | `paired_t` | 0.19782 (`n.s.`) |
| `cpu` | `quant_int8_dynamic` | `inference_co2e_g` | +0.001 ± 0.002 | 0.1865 | 0.19782 | 0.31250 | `paired_t` | 0.19782 (`n.s.`) |
| `cpu` | `quant_int8_static` | `top1_accuracy` | -0.654 ± 0.306 | 0.3557 | 0.00876 | 0.06250 | `paired_t` | 0.00876 (`**`) |
| `cpu` | `quant_int8_static` | `latency_ms_per_sample` | -3.863 ± 0.260 | 0.4307 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cpu` | `quant_int8_static` | `energy_per_1000_inferences_j` | -180.399 ± 6.155 | 0.4868 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cpu` | `quant_int8_static` | `inference_co2e_g` | -0.075 ± 0.003 | 0.4868 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cpu` | `hybrid_prune30_int8_static` | `top1_accuracy` | -1.236 ± 0.169 | 0.2096 | 0.00008 | 0.06250 | `paired_t` | 0.00008 (`***`) |
| `cpu` | `hybrid_prune30_int8_static` | `latency_ms_per_sample` | -4.609 ± 0.366 | 0.0961 | 0.00001 | 0.06250 | `paired_t` | 0.00001 (`***`) |
| `cpu` | `hybrid_prune30_int8_static` | `energy_per_1000_inferences_j` | -217.297 ± 7.138 | 0.7165 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cpu` | `hybrid_prune30_int8_static` | `inference_co2e_g` | -0.091 ± 0.003 | 0.7165 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cpu` | `hybrid_prune50_int8_static` | `top1_accuracy` | -1.908 ± 0.187 | 0.4375 | 0.00002 | 0.06250 | `paired_t` | 0.00002 (`***`) |
| `cpu` | `hybrid_prune50_int8_static` | `latency_ms_per_sample` | -5.047 ± 0.404 | 0.0814 | 0.00001 | 0.06250 | `paired_t` | 0.00001 (`***`) |
| `cpu` | `hybrid_prune50_int8_static` | `energy_per_1000_inferences_j` | -240.310 ± 9.583 | 0.7808 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
| `cpu` | `hybrid_prune50_int8_static` | `inference_co2e_g` | -0.100 ± 0.004 | 0.7808 | 0.00000 | 0.06250 | `paired_t` | 0.00000 (`***`) |
