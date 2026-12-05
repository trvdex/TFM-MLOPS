# TFM Green AI MLOps — Pipeline Automatizado de Compresión y Auditoría Energética

Repositorio reproducible para el Trabajo de Fin de Máster (**Tipo 1: Piloto experimental**) orientado a cuantificar de forma empírica el compromiso (*trade-off*) entre **rendimiento predictivo**, **eficiencia computacional**, **consumo energético físico (J / Wh)** y **huella de carbono equivalente ($\text{CO}_2\text{e}$)** aplicando técnicas de compresión (*Pruning* y *Quantization*) sobre **ResNet-18** (y variante **ResNet-50**) en **CIFAR-10**.

---

## Arquitectura del repositorio (Fases 1–4)

```text
tfm-green-ai-mlops/
├── .devcontainer/
│   └── devcontainer.json              # Entorno reproducible para GitHub Codespaces (Fase 1)
├── configs/
│   ├── phase1_smoke.yaml              # Validación rápida en CPU sobre submuestra CIFAR-10
│   ├── phase2_colab.yaml              # Prototipado acelerado en Google Colab / Kaggle (T4)
│   └── phase3_local_controlled.yaml   # Experimentación controlada local (N=5 semillas, cool-down)
├── src/
│   ├── utils/                         # Semillas deterministas, carga YAML, metadatos Git/hardware
│   ├── data/                          # DataLoaders deterministas de CIFAR-10 y modo sintético
│   ├── models/                        # Factoría ResNet-18/50 cuantizable adaptada a 32×32
│   ├── compression/                   # Pruning (L1 no estructurado, L2 estructurado físico) y Quantization (FP16, INT8)
│   ├── telemetry/                     # Sonda dual (CodeCarbon + PyJoules + NVML) y cool-down térmico
│   ├── evaluation/                    # Accuracy, Macro-F1, MB en disco, parámetros no nulos, MACs/FLOPs, latencia
│   ├── analysis/                      # Deltas Δ%, umbral de amortización N* y frontera de Pareto
│   ├── tracking/                      # Conector MLflow local con trazabilidad Git y hardware
│   └── pipeline/                      # Bucle de entrenamiento instrumentado y orquestador de experimentos
├── tests/                             # Suite de tests unitarios y de integración (pytest)
├── run_experiment.py                  # Punto de entrada único por CLI
├── requirements.txt                   # Dependencias base (Fase 1 / Codespaces / Colab / Windows)
└── requirements-linux-rapl.txt        # Dependencia opcional PyJoules para contadores RAPL en Linux
```

---

## Trazabilidad con el Capítulo 3 de la memoria

- **OE2 (Pipeline MLOps modular y determinista)**: `src/tracking/mlflow_logger.py`, `src/utils/seed.py`, `configs/*.yaml` y `src/telemetry/energy_monitor.py` registran el 100 % de las ejecuciones con hash de commit Git, hiperparámetros, energía en julios/Wh y emisiones con intensidad de carbono constante ($\text{CO}_2\text{e} = E \times I_{\text{red}}$).
- **OE3 (Baseline FP32)**: `build_resnet_cifar("resnet18", num_classes=10)` adapta la convolución inicial a imágenes `32×32` (`3×3`, `stride=1`, sin `MaxPool2d`).
- **OE4 (Compresión)**:
  - *Pruning no estructurado L1* (`apply_unstructured_l1_pruning`): anula pesos manteniendo tensores densos para demostrar la brecha entre dispersión teórica y ahorro real de julios.
  - *Pruning estructurado L2 por filtros* (`apply_structured_filter_pruning`): compacta físicamente canales acoplados respetando las conexiones residuales (*skip connections*), reduciendo tamaño en disco y MACs/FLOPs reales.
  - *Quantization* (`apply_fp16_quantization`, `apply_int8_dynamic_quantization`, `apply_int8_static_quantization`) y *composición híbrida secuencial* (`hybrid_pruning_quantization`).
- **OE5 (Control ambiental en Fase 3)**: Protocolo con *warm-up*, pausas de enfriamiento térmico (`wait_for_thermal_cooldown`) y $N=5$ semillas independientes.
- **OE6 (Análisis multicriterio)**: Cálculo automático de $\Delta\%$, punto de equilibrio $N^* = \Delta E_{\text{opt}} / (e_{\text{base}} - e_{\text{comp}})$ y frontera de optimalidad de Pareto en `src/analysis/multicriteria.py`.

---

## Inicio rápido — Fase 1 (Local Windows o GitHub Codespaces)

### 1. En GitHub Codespaces (automático)
Al abrir el repositorio en GitHub Codespaces, `.devcontainer/devcontainer.json` instala automáticamente Python 3.12, PyTorch CPU y `requirements.txt`.

### 2. En local (Windows PowerShell, Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Ejecutar tests unitarios y de integración
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Ejecutar el *smoke test* completo de Fase 1 sobre CIFAR-10
```powershell
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase1_smoke.yaml
```

### 5. Inspeccionar resultados en MLflow UI
```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

---

## Preparación para Fase 3 (Estación local dedicada con NVIDIA GTX 1650)

Cuando pases a la **Fase 3** en tu equipo con **NVIDIA GeForce GTX 1650** (CUDA), reemplaza la versión CPU de PyTorch por la versión CUDA en `.venv` antes de ejecutar `configs/phase3_local_controlled.yaml`:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml
```

También puedes ejecutar por tandas de semillas y reanudar sin repetir el entrenamiento previo usando `--seeds` y `--resume`:
```powershell
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml --seeds 42
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml --resume
```

Para la prueba complementaria de inferencia en CPU de bajo consumo (**Intel Core i7-1355U**, comparando FP32 frente a INT8 estático):
```powershell
.\.venv\Scripts\python.exe run_experiment.py --config configs/phase3_local_controlled.yaml --device cpu --seeds 42 --treatments baseline_fp32_cpu,quant_int8_static
```

---

## Control de versiones y autoría (Guía UNIR)

El repositorio está inicializado con `git init -b main` sin commits previos para que realices el primer commit y la subida a tu repositorio de GitHub bajo tu usuario autorizado:

```powershell
git add .
git commit -m "feat: estructura modular MLOps e instrumentacion energetica (Fase 1)"
git remote add origin <URL_DE_TU_REPOSITORIO_GITHUB>
git push -u origin main
```
