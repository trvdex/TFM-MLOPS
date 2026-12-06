# TFM Green AI MLOps — Pipeline Automatizado de Compresión y Auditoría Energética

Repositorio reproducible del Trabajo de Fin de Máster (**Tipo 1: Piloto experimental**) **"Hacia una IA más Sostenible"**, orientado a cuantificar empíricamente el compromiso (*trade-off*) entre **rendimiento predictivo**, **eficiencia computacional**, **consumo energético físico (J / Wh)**, **latencia** y **huella de carbono equivalente ($\text{CO}_2\text{e}$)** al aplicar técnicas de compresión (*Pruning* y *Quantization*) sobre **ResNet-18** en **CIFAR-10**.

---

## Síntesis de Resultados Experimentales (Fase 3–4, $N = 5$ semillas)

Protocolo controlado en estación local dedicada (**NVIDIA GeForce GTX 1650** + **AMD Ryzen 5 5600H**), con 5 semillas independientes (`42, 123, 456, 789, 1024`), *warm-up*, pausas de estabilización térmica e intensidad de carbono constante ($I_{\text{red}} = 150\,\text{gCO}_2\text{e/kWh}$):

| Escenario | Tratamiento | Accuracy Top-1 (%) | Disco (MB) | Latencia (ms/img) | Energía / 1.000 inf (J) | $\Delta E$ vs. Baseline | $p$ (pareado) | Amortización $N^*$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GPU CUDA** | `baseline_fp32` | 93.99 ± 0.23 | 42.70 | 0.692 ± 0.006 | 45.12 ± 2.95 | — | — | — |
| **GPU CUDA** | `prune_unstructured_l1_30` | 93.89 | 42.70 | 0.694 | 44.65 ± 2.70 | -1.0 % | `0.067 (n.s.)` | ~1.91×10⁸ |
| **GPU CUDA** | `prune_unstructured_l1_50` | 93.83 | 42.70 | 0.706 | 45.45 ± 2.21 | +0.9 % | `0.625 (n.s.)` | ∞ |
| **GPU CUDA** | `prune_structured_l2_30` | 93.43 | 20.93 | 0.565 | 34.29 ± 1.72 | -23.8 % | `0.00058 (***)` | ~7.21×10⁶ |
| **GPU CUDA** | `prune_structured_l2_50` | 92.98 ± 0.13 | 10.73 | 0.440 ± 0.005 | 23.65 ± 1.10 | -47.5 % | `0.00004 (***)` | ~2.41×10⁶ |
| **GPU CUDA** | `quant_fp16` | 93.99 | 21.37 | 2.380 ± 0.005 | 131.43 ± 8.73 | +192.1 % | `0.00002 (***)` | ∞ |
| **GPU CUDA** | `hybrid_prune50_fp16` | 92.97 | 5.38 | 0.885 | 52.80 ± 2.72 | +17.2 % | `0.0625 (n.s.)` | ∞ |
| **CPU / Edge** | `baseline_fp32_cpu` | 93.99 ± 0.23 | 42.70 | 5.838 ± 0.437 | 269.94 ± 9.61 | — | — | — |
| **CPU / Edge** | `quant_int8_dynamic` | 93.99 | 42.69 | 5.939 | 273.50 ± 9.12 | +1.3 % | `0.198 (n.s.)` | ∞ |
| **CPU / Edge** | `quant_int8_static` | 93.34 ± 0.43 | 10.78 | 1.975 ± 0.189 | 89.54 ± 4.34 | -66.8 % | `<0.00001 (***)` | ~1.235 |
| **CPU / Edge** | `hybrid_prune30_int8_static` | 92.76 | 5.32 | 1.228 | 52.64 ± 3.50 | -80.5 % | `<0.00001 (***)` | ~3.60×10⁵ |
| **CPU / Edge** | `hybrid_prune50_int8_static` | 92.08 ± 0.30 | 2.75 | 0.790 ± 0.036 | 29.63 ± 1.98 | -89.0 % | `<0.00001 (***)` | ~2.16×10⁵ |

### Hallazgos clave

1. **Poda no estructurada vs. poda estructurada física en GPU**: `prune_unstructured_l1_30/50` anulan pesos en tensores densos sin lograr ahorro energético significativo ($p = 0.067$ y $p = 0.625$), mientras que `prune_structured_l2_50` elimina filtros completos reduciendo tamaño y GFLOPs un **-75 %**, energía un **-47.5 %** ($p = 0.00004$) y latencia un **-36.4 %** ($p < 0.00001$).
2. **Paradoja hardware de `FP16` (Tesla T4 vs. GTX 1650)**: En Tesla T4 (con *Tensor Cores*, Fase 2) `quant_fp16` redujo la energía en un `-29.5 %`; en la GTX 1650 (arquitectura Turing TU117 sin *Tensor Cores*) penaliza gravemente el rendimiento (**+192.1 %** energía y **+243.7 %** latencia).
3. **`INT8` estático y modelos híbridos en CPU/Edge**: `quant_int8_dynamic` no beneficia a CNNs (`+1.3 %`, `n.s.`). En cambio, `quant_int8_static` ahorra **-66.8 %** de energía y amortiza en **~1.235 inferencias**, y `hybrid_prune50_int8_static` en CPU (`29.63 J/1000 inf`, `2.75 MB`) consume un **34.3 % menos energía** que `baseline_fp32` en la GPU dedicada GTX 1650 (`45.12 J/1000 inf`).

---

## Arquitectura del Repositorio

```text
tfm-green-ai-mlops/
├── .github/workflows/
│   └── ci.yml                         # CI automático (pytest + reproducibilidad Fase 4)
├── .devcontainer/
│   └── devcontainer.json              # Entorno reproducible para GitHub Codespaces
├── app/
│   └── dashboard.py                   # Dashboard interactivo Streamlit/Plotly (Pareto 2D/3D, N=5, N*, CO2e)
├── configs/
│   ├── phase1_smoke.yaml              # Validación rápida en CPU sobre submuestra CIFAR-10
│   ├── phase2_colab.yaml              # Prototipado acelerado en Google Colab / Kaggle (T4)
│   └── phase3_local_controlled.yaml   # Experimentación controlada local (N=5 semillas, cool-down)
├── docs/
│   ├── resumen_experimental_TFM.md    # Síntesis experimental completa (Fases 1–4)
│   └── guia_dashboard_TFM.md          # Guía funcional del dashboard y guion de defensa
├── results/
│   ├── phase3_gtx1650/                # Dataset consolidado (summary.csv, summary.json, README.md)
│   └── phase4_analysis/               # Tablas estadísticas (CSV/MD) y 4 figuras a 300 DPI (PNG)
├── src/
│   ├── utils/                         # Semillas deterministas, carga YAML, metadatos Git/hardware
│   ├── data/                          # DataLoaders deterministas de CIFAR-10 y modo sintético
│   ├── models/                        # Factoría ResNet-18/50 cuantizable adaptada a 32×32
│   ├── compression/                   # Pruning (L1 no estructurado, L2 estructurado físico) y Quantization (FP16, INT8)
│   ├── telemetry/                     # Sonda dual (CodeCarbon + PyJoules + NVML) y cool-down térmico
│   ├── evaluation/                    # Accuracy, Macro-F1, MB en disco, parámetros no nulos, MACs/FLOPs, latencia
│   ├── analysis/                      # Deltas Δ%, amortización N*, Pareto 2D/3D y contrastes (Shapiro-Wilk, t/Wilcoxon)
│   ├── tracking/                      # Conector MLflow local con trazabilidad Git y hardware
│   └── pipeline/                      # Bucle de entrenamiento instrumentado y orquestador de experimentos
├── tests/                             # Suite de tests unitarios, integración, estadística y AppTest
├── generate_phase4_report.py          # Generador reproducible de tablas y figuras (300 DPI)
├── run_experiment.py                  # Punto de entrada único por CLI para experimentación
├── pyproject.toml                     # Metadatos del paquete y configuración de pytest/ruff
├── requirements.txt                   # Dependencias base (CPU / Windows / Codespaces / CI)
└── requirements-linux-rapl.txt        # Dependencia opcional PyJoules para contadores RAPL en Linux
```

---

## Trazabilidad con los Objetivos del TFM (Capítulos 3–4)

| Objetivo | Componentes principales | Documentación / Salida |
| --- | --- | --- |
| **OE2 (Pipeline MLOps modular y trazable)** | `src/tracking/mlflow_logger.py`, `src/utils/seed.py`, `configs/*.yaml`, `.github/workflows/ci.yml` | MLflow SQLite + trazabilidad Git/hardware y CI |
| **OE3 (Baseline FP32 adaptado)** | `src/models/resnet_cifar.py` (`build_resnet_cifar`) | Convolución `3×3`, `stride=1` para CIFAR-10 |
| **OE4 (Pruning y Quantization)** | `src/compression/pruning.py`, `src/compression/quantization.py` | Poda L1/L2 física, FP16, INT8 dinámico/estático e híbridos |
| **OE5 (Control ambiental y $N=5$ réplicas)** | `src/telemetry/energy_monitor.py`, `configs/phase3_local_controlled.yaml` | Sonda CodeCarbon + NVML, *warm-up* y *cool-down* térmico |
| **OE6 (Análisis multicriterio y transferencia)** | `src/analysis/multicriteria.py`, `src/analysis/statistics.py`, `generate_phase4_report.py`, `app/dashboard.py` | Tablas `results/phase4_analysis/`, figuras 300 DPI y dashboard |

---

## Guía de Uso y Reproducción

### 1. Instalación en local (Windows PowerShell, Python 3.12)

Entorno base (CPU, tests, análisis Fase 4 y dashboard):
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para ejecutar entrenamiento e inferencia CUDA en GPU NVIDIA (p. ej. GTX 1650):
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### 2. Ejecutar la suite completa de tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Lanzar el Dashboard Interactivo (Streamlit + Plotly)

```powershell
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```

Consulta la guía detallada de uso y el guion de defensa en [docs/guia_dashboard_TFM.md](docs/guia_dashboard_TFM.md).

### 4. Regenerar las tablas estadísticas y figuras (300 DPI) de Fase 4

```powershell
.\.venv\Scripts\python.exe generate_phase4_report.py --input results/phase3_gtx1650/summary.csv --output-dir results/phase4_analysis
```

### 5. Reproducir experimentos (`run_experiment.py`) e inspeccionar MLflow

```powershell
# Smoke test rápido (Fase 1)
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase1_smoke.yaml

# Experimento controlado completo (Fase 3, N=5 semillas) o reanudación
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml --seeds 42
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml --resume

# Prueba complementaria opcional en CPU portátil de bajo consumo
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml --device cpu --seeds 42 --treatments baseline_fp32_cpu,quant_int8_static

# Interfaz local de MLflow
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

---

## Documentación Adicional

* [docs/resumen_experimental_TFM.md](docs/resumen_experimental_TFM.md) — Resumen de resultados de Fases 1–4, tablas consolidadas y discusión técnica.
* [docs/guia_dashboard_TFM.md](docs/guia_dashboard_TFM.md) — Documentación funcional del dashboard (`app/dashboard.py`) y guion de presentación en vivo.
* [results/phase4_analysis/phase4_tables.md](results/phase4_analysis/phase4_tables.md) — Tablas maestras y contrastes pareados listos para la memoria.
