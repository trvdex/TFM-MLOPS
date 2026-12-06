# Resultados Experimentales — Fase 3 (Estación Local Dedicada)

Conjunto consolidado de datos empíricos de la **Fase 3** del TFM (*«Hacia una IA más sostenible: MLOps y técnicas de IA eficiente»*).

## Ficha técnica del experimento (OE5)

* **Dataset**: CIFAR-10 completo (`45.000` train / `5.000` val / `10.000` test / `512` calibración INT8).
* **Arquitectura base**: `ResNet-18` cuantizable adaptada a `32×32` (`~11,17M` parámetros en FP32).
* **Semillas independientes ($N = 5$)**: `42, 123, 456, 789, 1024`.
* **Tratamientos evaluados (12)**:
  * Escenario GPU (`cuda`): `baseline_fp32`, `prune_unstructured_l1_30`, `prune_unstructured_l1_50`, `prune_structured_l2_30`, `prune_structured_l2_50`, `quant_fp16`, `hybrid_prune50_fp16`.
  * Escenario CPU/Edge (`cpu`): `baseline_fp32_cpu`, `quant_int8_dynamic`, `quant_int8_static`, `hybrid_prune30_int8_static`, `hybrid_prune50_int8_static`.
* **Total de ejecuciones válidas**: **60** ($5 \times 12$).
* **Hardware local**:
  * GPU: NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing TU117, Driver 581.83, CUDA 13.0).
  * CPU: AMD Ryzen 5 5600H (6 núcleos / 12 hilos, 45 W TDP).
  * RAM: 8 GB.
* **Entorno software**: Windows 11, Python `3.12.3`, PyTorch `2.14.1+cu126`, CodeCarbon `3.3.3` + NVML `50 ms`, MLflow `3.18.0`.
* **Controles ambientales aplicados**:
  * Alimentación por corriente eléctrica (plan de alto rendimiento) y aplicaciones en segundo plano cerradas.
  * `10` lotes de calentamiento (*warm-up*) previos a cada inferencia medida (`10.000` muestras).
  * Pausa térmica (*cool-down*) de `60 s` y temperatura GPU $\le 55\,^\circ\text{C}$ entre tratamientos.
  * Intensidad de carbono constante documentada: $I_{\text{red}} = 150.0\text{ gCO}_2\text{e/kWh}$.

## Archivos

* `summary.csv`: tabla maestra con las 60 ejecuciones, métricas de calidad predictiva, tamaño en disco, parámetros activos, MACs/GFLOPs, latencia, energía física, emisiones $\text{CO}_2\text{e}$, deltas porcentuales ($\Delta\%$), umbral de amortización ($N^*$) y optimalidad de Pareto por dispositivo.
* `summary.json`: equivalente estructurado en JSON para consumo programático y auditoría en Fase 4.
