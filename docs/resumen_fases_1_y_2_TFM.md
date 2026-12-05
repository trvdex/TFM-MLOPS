# Resumen Técnico y Metodológico — Fases 1 y 2 del Piloto Experimental (TFM)

Este documento sintetiza todo el trabajo realizado, las decisiones de ingeniería adoptadas y los resultados obtenidos durante las **Fases 1 y 2** del Trabajo de Fin de Máster (*«Hacia una IA más sostenible: MLOps y técnicas de IA eficiente»*), sirviendo tanto como guía de comprensión como base directa para la redacción de los **Capítulos 4 y 5** de la memoria (modalidad **Tipo 1: Piloto experimental**).

---

## 1. Estado global del proyecto y trazabilidad con la memoria (OE1–OE6)

| Fase metodológica | Entorno | Objetivo (Entrega 2, Tabla 5) | Estado actual | Entregable / Evidencia |
| :--- | :--- | :--- | :--- | :--- |
| **Fase 1: Desarrollo modular** | Local Windows + GitHub Codespaces (`.devcontainer`) | Diseño modular del pipeline MLOps, determinismo, compresión y sondas de telemetría | **Completada y verificada** | Repositorio modular en Git, `11/11` tests `pytest` en Windows y Linux/Colab, *smoke test* CIFAR-10 y MLflow |
| **Fase 2: Prototipado acelerado** | Google Colab (GPU **Tesla T4**, 15 GB VRAM) | Validar convergencia de ResNet-18 sobre CIFAR-10 completo y calibrar esquemas de poda y cuantización | **Completada y validada** | 9 tratamientos completados sobre 60.000 imágenes (`93.78 %` baseline), hiperparámetros congelados |
| **Fase 3: Experimentación controlada** | Estación local dedicada (**GTX 1650 + Ryzen 5 5600H**) | Medición física definitiva con aislamiento, *warm-up*, *cool-down* térmico y $N = 5$ semillas | **Preparada para ejecutar** | `configs/phase3_local_controlled.yaml` congelado, PyTorch CUDA (`cu126`) y reanudación incremental (`--resume`) |
| **Fase 4: Síntesis y dashboard** | Entorno local (Pandas / SciPy / Plotly / Streamlit) | Análisis estadístico ($\mu, \sigma$, IC 95 %, tests pareados), frontera de Pareto, $N^*$ y cuadro de mando | **Pendiente de datos de Fase 3** | Módulo analítico `src/analysis/multicriteria.py` ya implementado y probado |

---

## 2. Resumen de la Fase 1: Arquitectura MLOps e instrumentación

### 2.1 Estructura del repositorio y módulos (`src/`)

El código se ha organizado de forma desacoplada para que exactamente el mismo motor se ejecute en **Codespaces (Fase 1)**, **Google Colab (Fase 2)** y **estación local (Fase 3)** cambiando únicamente el fichero declarativo YAML:

* **Reproducibilidad y configuración (`src/utils/`)**:
  * `seed.py`: fija semillas simultáneas en `PYTHONHASHSEED`, `random`, `numpy`, `torch` CPU/CUDA, `cudnn.deterministic = True`, `cudnn.benchmark = False` y `torch.use_deterministic_algorithms(True, warn_only=True)`, además de generadores independientes para el barajado de `DataLoader`.
  * `config.py`: valida los ficheros YAML, resuelve el dispositivo (`auto`/`cpu`/`cuda`) y captura automáticamente los metadatos de trazabilidad (`git_commit`, `git_branch`, `git_dirty`, sistema operativo, versión de Python/PyTorch, CPU y GPU).
* **Ingesta de datos (`src/data/cifar10.py`)**:
  * Carga el conjunto público **CIFAR-10** (50.000 entrenamiento + 10.000 test, 10 clases balanceadas de `32×32` píxeles RGB), aplicando normalización estándar (`mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`), *data augmentation* (`RandomCrop(32, padding=4)` + `RandomHorizontalFlip`) en entrenamiento y partición determinista en `train` (45.000), `val` (5.000), `test` (10.000) y un subconjunto `calibration` (512 imágenes) para calibrar cuantización estática INT8.
  * Incluye soporte de submuestreo (`subset_size`) para pruebas rápidas y un modo sintético (`use_synthetic: true`) para tests unitarios sin acceso a red.
* **Factoría del modelo base (`src/models/resnet_cifar.py`)**:
  * Construye **ResNet-18** (y variante opcional **ResNet-50**) a partir de `torchvision.models.quantization`, sustituyendo la capa inicial de ImageNet (`conv1` `7×7` *stride* 2 + `maxpool`) por una convolución `3×3` *stride* 1 sin `maxpool` (`nn.Identity()`), adaptada a imágenes `32×32`.
  * Al derivar de `QuantizableResNet`, el modelo incorpora de serie `QuantStub`, `DeQuantStub`, sumas residuales `FloatFunctional` y fusión de capas (`fuse_model()`), permitiendo cuantización estática INT8 sin reescribir la arquitectura.
* **Operadores de compresión (`src/compression/`)**:
  * `pruning.py`: implementa dos estrategias contrastadas:
    1. **Poda no estructurada L1 (`apply_unstructured_l1_pruning`)**: anula globalmente el menor porcentaje de pesos por magnitud L1 y consolida las máscaras en ceros manteniendo la geometría densa de los tensores. Permite demostrar empíricamente que reducir parámetros teóricos mediante ceros dispersos no reduce el consumo real de energía en GPU densas.
    2. **Poda estructurada L2 con compactación física (`apply_structured_filter_pruning`)**: ordena los filtros por norma L2 y **reconstruye físicamente** capas `Conv2d`, `BatchNorm2d` y `Linear` más estrechas, respetando las dependencias acopladas de las conexiones residuales (*skip connections*) de `BasicBlock` y `Bottleneck`. Reduce de verdad el tamaño en disco, la memoria y los MACs/GFLOPs.
  * `quantization.py`: implementa **FP16** (`native_cuda_fp16` en GPU y *fallback* documentado en CPU), **INT8 dinámico** sobre capas lineales e **INT8 estático** post-entrenamiento (`fuse_model` → `prepare` → calibración → `convert`), seleccionando automáticamente el motor óptimo disponible (`x86`, `onednn`, `fbgemm` o `qnnpack`).
* **Telemetría energética dual (`src/telemetry/energy_monitor.py`)**:
  * Gestor de contexto `EnergyMonitor` que sincroniza CUDA (`torch.cuda.synchronize()`), mide duración con `time.perf_counter()` y combina:
    * **CodeCarbon** (`OfflineEmissionsTracker`) para consumo global de CPU/GPU/RAM en Wh y kWh.
    * **NVML** (`pynvml`, muestreo cada `50 ms` con integración trapezoidal) para capturar potencia instantánea en vatios, energía GPU en julios y temperatura máxima en °C incluso en ráfagas breves de inferencia.
    * **PyJoules** (defensivo en Linux con RAPL disponible).
  * Calcula emisiones con intensidad de carbono constante ($\text{CO}_2\text{e} = E_{\text{kWh}} \times I_{\text{red}}$, con $I_{\text{red}} = 150\text{ gCO}_2\text{e/kWh}$), aislando científicamente el efecto algorítmico frente a variaciones horarias del mix eléctrico.
  * Incluye `wait_for_thermal_cooldown()` para controlar temperatura y pausas entre tratamientos en la Fase 3.
* **Evaluación y análisis multicriterio (`src/evaluation/metrics.py` y `src/analysis/multicriteria.py`)**:
  * Mide todas las dimensiones de la **Tabla 6**: Top-1 Accuracy, Macro-F1, pérdida en test, tamaño serializado en disco (MB), parámetros totales y no nulos (incluyendo pesos empaquetados INT8), MACs y GFLOPs reales mediante *hooks*, latencia media/p50/p95 (`ms/muestra`), *throughput* (`img/s`), julios por 1.000 inferencias y gCO₂e.
  * Calcula variaciones porcentuales ($\Delta M\%$), umbral de amortización energética del coste de compresión ($N^* = \Delta E_{\text{opt}} / (e_{\text{base}} - e_{\text{comp}})$) y la **frontera de optimalidad de Pareto**.
* **Gobierno MLOps (`src/tracking/mlflow_logger.py` y `src/pipeline/`)**:
  * Registra automáticamente cada experimento en **MLflow** local sobre base de datos SQLite (`mlruns/mlflow.db`) con etiquetas de Git y hardware, hiperparámetros YAML aplanados, métricas y artefactos JSON.

### 2.2 Verificación conseguida en la Fase 1

1. **Suite automatizada `pytest -v`**: **11/11 tests superados** tanto en local (Windows 11, Python 3.12.3) como en Google Colab (Linux, Python 3.13.16).
2. **Smoke test real sobre CIFAR-10 (`configs/phase1_smoke.yaml`)**: los 7 tratamientos iniciales se ejecutaron de principio a fin y quedaron registrados en `mlruns/mlflow.db`, confirmando además que la sonda **NVML** lee correctamente la **GTX 1650** local (temperaturas registradas entre `49.0 °C` y `53.0 °C`).
3. **Incidencia resuelta durante la subida a GitHub**: `.gitignore` contenía `data/` sin barra inicial, lo que ocultaba también `src/data/`. Se corrigió anclando a raíz (`/data/`, `/mlruns/`, `/outputs/`, `/artifacts/`), verificando que `src/data/cifar10.py` quedara incluido en el repositorio.

---

## 3. Resumen de la Fase 2: Prototipado en Google Colab (Tesla T4) y resultados

### 3.1 Configuración ejecutada
Se ejecutó `configs/phase2_colab.yaml` sobre una GPU **NVIDIA Tesla T4** (15 GB VRAM) en Google Colab con el dataset **CIFAR-10 completo** (`45.000` train / `5.000` val / `10.000` test / `512` calibración), `seed = 42`, `batch_size = 128`, `60` épocas para el modelo base (`SGD`, `lr = 0.05`, `momentum = 0.9`, `weight_decay = 5e-4`, `CosineAnnealingLR`) y `15` épocas de *fine-tuning* (`lr = 0.01`) tras la poda.

### 3.2 Tabla de resultados obtenidos en Fase 2

| Tratamiento | Dispositivo eval. | Top-1 Acc (%) | Macro-F1 | Tamaño disco (MB) | Parámetros activos | GFLOPs | Latencia (ms/img) | Energía (J / 1000 inf) | CO₂e inf. (g) | Pareto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_fp32` | `cuda` | 93.78 | 0.9377 | 42.70 | 11.173.962 | 1.111 | 0.342 | 27.98 | 0.0117 | No |
| `prune_unstructured_l1_30` | `cuda` | 93.75 | 0.9374 | 42.70 | 7.824.656 | 1.111 | 0.431 | 34.00 | 0.0142 | No |
| `prune_unstructured_l1_50` | `cuda` | 93.78 | 0.9377 | 42.70 | 5.591.786 | 1.111 | 0.390 | 31.21 | 0.0130 | No |
| `prune_structured_l2_30` | `cuda` | 93.17 | 0.9315 | 20.93 | 5.471.080 | 0.547 | 0.397 | 29.44 | 0.0123 | No |
| `prune_structured_l2_50` | `cuda` | 92.81 | 0.9280 | 10.73 | 2.797.610 | 0.279 | 0.238 | 16.31 | 0.0068 | **Sí** |
| `quant_fp16` | `cuda` | 93.78 | 0.9377 | 21.37 | 11.173.902 | 1.111 | 0.284 | 19.73 | 0.0082 | **Sí** |
| `quant_int8_dynamic` | `cpu` | 93.76 | 0.9375 | 42.69 | 11.173.916 | 1.111 | 14.657 | 702.29 | 0.2926 | No |
| `quant_int8_static` | `cpu` | 93.83 | 0.9382 | 10.78 | 11.016.910 | 1.111 | 10.488 | 508.16 | 0.2117 | **Sí** |
| `hybrid_prune30_int8_static` | `cpu` | 93.21 | 0.9320 | 5.32 | 5.396.017 | 0.547 | 6.947 | 320.91 | 0.1337 | No |

*(Nota metodológica: conforme al diseño experimental, las magnitudes energéticas de Colab son exploratorias debido al entorno multi-tenant; los valores oficiales de energía y potencia se capturan en la Fase 3 local).*

### 3.3 Conclusiones clave de la Fase 2

1. **Convergencia validada**: `baseline_fp32` alcanzó **93.78 %** de exactitud y **0.9377** de Macro-F1 en 60 épocas, confirmando la validez de la adaptación de ResNet-18 a `32×32` y congelando el esquema de entrenamiento.
2. **Confirmación empírica de la hipótesis sobre poda (OE1 y OE4)**: la poda no estructurada (`l1_30` y `l1_50`) reduce hasta el 50 % de parámetros activos manteniendo la exactitud (`93.78 %`), pero no compacta el archivo (`42.70 MB`), ni reduce GFLOPs (`1.111`), ni ahorra latencia ni energía en GPU (`31.21–34.00 J` vs `27.98 J`). En contraste, la **poda estructurada física (`l2_50`)** reduce el tamaño y los GFLOPs un **-75 %** (`10.73 MB`, `0.279 GFLOPs`) y recorta un **-41.7 %** la energía en GPU (`16.31 J/1000 inf`) perdiendo menos de 1 punto (`92.81 %`).
3. **Eficiencia sin pérdidas con FP16 en GPU**: `quant_fp16` conserva **exactamente el mismo `93.78 %`** que FP32, reduce a la mitad el almacenamiento (`21.37 MB`) y ahorra un **-29.5 % de energía en inferencia** sin necesidad de reajuste.
4. **Compactación extrema en CPU/Edge con INT8**: `quant_int8_static` iguala o supera ligeramente al baseline (`93.83 %`) reduciendo **4×** el peso en disco (`10.78 MB`), mientras la combinación secuencial `hybrid_prune30_int8_static` comprime el modelo **8×** (`5.32 MB`) con `93.21 %` y reduce más de la mitad la energía en CPU frente a INT8 dinámico (`320.91 J` vs `702.29 J`).
5. **Justificación empírica de la Fase 3 local**: en la T4 compartida de Colab, `prune_structured_l2_30` presentó ligeramente mayor latencia (`0.397 ms`) que el baseline (`0.342 ms`) pese a tener la mitad de GFLOPs, evidenciando la variabilidad *multi-tenant* en la nube y la necesidad de la experimentación local aislada y repetida ($N \ge 5$).

---

## 4. Mejoras aplicadas antes de lanzar la Fase 3

A partir de lo observado en la Fase 2, se han incorporado cuatro mejoras al pipeline antes de iniciar las réplicas locales en la **GTX 1650**:

1. **Comparativa justa separada por escenario hardware (`cuda` y `cpu`)**:
   * Se añade el tratamiento `baseline_fp32_cpu` (evalúa en CPU el mismo modelo base ya entrenado, sin coste de reentrenamiento).
   * Los $\Delta\%$, el umbral de amortización $N^*$ y la frontera de Pareto se calculan **por dispositivo** (`cuda` frente a `baseline_fp32`, y `cpu` frente a `baseline_fp32_cpu`), evitando mezclar vatios de GPU dedicada con vatios de CPU.
2. **Nuevos tratamientos híbridos de máxima compresión**:
   * `hybrid_prune50_fp16` en GPU (`cuda`): poda estructurada 50 % + FP16 (~`5.4 MB`).
   * `hybrid_prune50_int8_static` en CPU/Edge (`cpu`): poda estructurada 50 % + INT8 estático (~`2.7 MB`, compresión ~16×).
3. **Tolerancia a fallos y reanudación (`--resume` y `--seeds`)**:
   * Guardado automático de `summary.csv`/`summary.json` tras cada tratamiento y caché de pesos del modelo base por semilla (`outputs/<exp>/checkpoints/`), permitiendo ejecutar la batería en tandas (por ejemplo, semilla a semilla) sin perder progreso.
4. **Trazas limpias en directo**: impresión por época de pérdida, exactitud, duración y Wh, y supresión de avisos repetitivos de CodeCarbon.

---

## 5. Cómo aprovechar este documento para redactar la memoria del TFM

* **Capítulo 4 (Descripción detallada del experimento)**:
  * *Tecnologías e instrumentación*: usar la Sección 2.1 para justificar PyTorch (`QuantizableResNet`, poda física vs. máscara L1, FP16/INT8), la sonda dual CodeCarbon + NVML (50 ms) con $I_{\text{red}}$ constante y MLflow SQLite + Git.
  * *Organización del piloto y desarrollo*: usar la Sección 1, 2.2 y 3.1 para documentar la progresión en 4 fases (Codespaces → Colab T4 → estación local GTX 1650 + Ryzen 5 5600H).
  * *Validación previa (Fase 2)*: citar los resultados de la Sección 3.2 y 3.3 como justificación de la congelación de hiperparámetros (`60` épocas + `15` de *fine-tuning*) y de la necesidad de la Fase 3 local.
* **Capítulo 5 (Descripción de los resultados)**:
  * Los datos definitivos vendrán de `outputs/phase3_local_controlled/summary.csv` ($N = 5$ semillas con $\mu \pm \sigma$, IC 95 % y test de significación), separados limpiamente en **Escenario 1: Aceleración GPU (`cuda`)** y **Escenario 2: Despliegue CPU / Edge (`cpu`)**.
