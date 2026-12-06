# Guía Completa del Dashboard Multicriterio (Fase 4 / OE6)

Este documento describe en detalle cada componente del dashboard interactivo desarrollado en `app/dashboard.py` (con Streamlit y Plotly) para el TFM **"Hacia una IA más Sostenible"**, qué fuentes de datos consume, para qué sirve cada control, métrica, gráfica y tabla, y cómo presentarlo en la defensa oral ante el tribunal.

---

## 1. Lanzamiento y Fuentes de Datos

### Cómo ejecutarlo en local

Desde la raíz del repositorio (`tfm-green-ai-mlops`):

```powershell
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```

### Fuentes de datos que carga (`load_dashboard_data`)

Por defecto lee los archivos consolidados de Fase 3 y Fase 4:

| Archivo | Contenido | Uso en el dashboard |
| --- | --- | --- |
| `results/phase3_gtx1650/summary.csv` | **60 ejecuciones individuales** (`12 tratamientos × 5 semillas`: `42, 123, 456, 789, 1024`) sobre ResNet-18 en CIFAR-10 | Alimenta los diagramas de caja (*boxplots*) por semilla en la pestaña 2 |
| `results/phase4_analysis/master_table_all.csv` | **Tabla maestra agregada** ($N=5$: medias, desviaciones típicas $\sigma$, IC del 95 %, tamaño en disco, GFLOPs, $N^*$ y marcas `is_pareto_2d` / `is_pareto_3d`) | Alimenta KPIs, gráficas de Pareto 2D/3D, barras IC 95 %, curvas de amortización, simulador CO₂e y tabla maestra |
| `results/phase4_analysis/hypothesis_tests.csv` | **Contrastes de hipótesis pareados** por semilla frente a su *baseline* (test de normalidad Shapiro-Wilk, $t$-Student pareado, Wilcoxon y rango de significancia `*`/`**`/`***`/`n.s.`) | Alimenta la segunda tabla de la pestaña 4 |

> Si faltasen `master_table_all.csv` o `hypothesis_tests.csv`, `load_dashboard_data()` los recalcula al vuelo mediante `aggregate_phase3_statistics(raw_df)` siempre que exista `results/phase3_gtx1650/summary.csv`.

---

## 2. Barra Lateral (Panel de Control Global)

El panel izquierdo contiene dos bloques de controles que actualizan las gráficas y simulaciones en tiempo real:

### A. Configuración del análisis
1. **`Escenario hardware`** (`GPU CUDA (GTX 1650)` vs. `CPU / Edge (Ryzen 5 5600H)`):
   * Separa los tratamientos según el dispositivo donde se midió su inferencia real, evitando comparaciones heterogéneas dentro del mismo plano estadístico:
     * **GPU CUDA (GTX 1650)**: `baseline_fp32`, `prune_unstructured_l1_30`, `prune_unstructured_l1_50`, `prune_structured_l2_30`, `prune_structured_l2_50`, `quant_fp16` y `hybrid_prune50_fp16`.
     * **CPU / Edge (Ryzen 5 5600H)**: `baseline_fp32_cpu`, `quant_int8_dynamic`, `quant_int8_static`, `hybrid_prune30_int8_static` y `hybrid_prune50_int8_static`.
2. **`Tratamientos visibles`**:
   * Selector múltiple para ocultar o mostrar técnicas concretas dentro de los gráficos y tablas sin alterar el cálculo global de métricas base (por defecto están todos seleccionados).

### B. Simulador de Producción y CO₂e
Controla los parámetros del escenario de despliegue reflejado en la **Pestaña 3 (`Amortización N* y Simulador CO₂e`)**:
1. **`Intensidad de carbono I_red (gCO₂e / kWh)`** (rango `20–600`, paso `10`, defecto `150.0`): Factor de emisión de la red eléctrica donde opera el servicio (p. ej., mix eléctrico con alta proporción renovable frente a redes basadas en combustibles fósiles).
2. **`Modelo comprimido a simular`**: Selector del tratamiento optimizado (excluyendo el *baseline*) sobre el que se calcula el balance energético neto.
3. **`Predicciones diarias en producción`** (rango `100–10.000.000`, defecto `50.000`): Volumen de tráfico diario estimado del modelo en producción.
4. **`Horizonte temporal (días)`** (rango `1–365`, defecto `90`): Ventana temporal de operación para evaluar si el ahorro acumulado de inferencia compensa el coste de *fine-tuning*/compresión.

---

## 3. Fila Superior de KPIs (Tarjetas Resumen)

Justo debajo de la cabecera aparecen **4 indicadores clave**:

1. **`Máximo ahorro energético (CUDA / CPU)`**: Mayor reducción porcentual media de energía por cada 1.000 inferencias respecto al *baseline* dentro del escenario y selección actuales (`-delta_energy_per_1000_pct_mean`). En GPU alcanza **47.5%** (`Prune L2 50%`) y en CPU alcanza **89.0%** (`Prune 50% + INT8`).
2. **`Compactación máxima en disco`**: Factor de compresión máximo entre el mayor y el menor tamaño en disco visibles (`max_disk / min_disk`) junto con el tamaño mínimo alcanzado en MB (en GPU llega a `42.70 MB → 5.38 MB`, ~`7.9×` con `hybrid_prune50_fp16` — o `4.0×` / `10.73 MB` con `prune_structured_l2_50`; en CPU hasta `2.75 MB`, ~`15.5×`).
3. **`Mejor exactitud Pareto`**: Máxima *Top-1 accuracy* media observada entre los tratamientos marcados como no dominados en 3D (`is_pareto_3d == True`) dentro del escenario activo.
4. **`CPU híbrida 50%+INT8 vs GPU base`**: Comparativa fija transversal entre `hybrid_prune50_int8_static` ejecutado en CPU (`29.63 J / 1000 inf`) frente a `baseline_fp32` en GPU CUDA (`45.12 J / 1000 inf`). Muestra directamente **`-34.3% energía`**, demostrando que un modelo híbrido podado y cuantizado en CPU consume un 34,3 % menos energía que el modelo original ejecutándose en GPU dedicada.

---

## 4. Detalle de las 5 Pestañas del Dashboard

### Pestaña 1: `Frontera de Pareto (2D / 3D)`
Sirve para responder visualmente qué técnicas logran el mejor compromiso multicriterio sin perder exactitud innecesariamente.

* **Arriba — Frontera de Pareto 2D (`build_pareto_2d_figure`)**:
  * **Eje X**: Energía por 1.000 inferencias (`J`). Cuanto más a la izquierda, más eficiente energéticamente.
  * **Eje Y**: Tasa de error (`100 - Accuracy (%)`). Cuanto más abajo, mayor precisión.
  * **Tamaño del marcador**: Proporcional al tamaño del modelo en disco (`MB`).
  * **Barras de error**: $\pm 1\sigma$ sobre las $N=5$ semillas tanto en energía como en exactitud.
  * **Colores y formas**: Los diamantes verde azulado (`#0f766e`) conectados por una línea forman la **Frontera de Pareto 2D** (tratamientos no dominados); los círculos grises (`#64748b`) son tratamientos dominados.
  * **Línea azul punteada vertical (solo en modo CPU / Edge)**: Muestra la referencia del *baseline* en GPU (`45.1 J / 1000 inf`), permitiendo ver de un vistazo qué modelos de CPU consumen menos energía que la GPU sin optimizar (`Prune 30% + INT8` y `Prune 50% + INT8`).
* **Abajo — Frontera de Pareto 3D (`build_pareto_3d_figure`)**:
  * Añade la **latencia por muestra (`ms`)** en el tercer eje espacial (`X` = Energía, `Y` = Latencia, `Z` = Error %) con rotación, zoom y *hover* interactivos.
  * Destaca en diamante verde azulado (`#14b8a6`) los modelos óptimos de Pareto 3D y en círculo ámbar (`#f59e0b`) los dominados.

> **Matiz metodológico útil para la defensa**: `is_pareto_2d` y `is_pareto_3d` se calculan matemáticamente sobre las medias sin redondear. Por eso, en GPU aparecen puntualmente marcados `Quant FP16` (`93.994%` vs `93.992%` del *baseline*, $p = 0{,}37$ n.s.) o `Prune L1 30%` (`44.65 J` vs `45.12 J`, $p = 0{,}067$ n.s.) aunque sus diferencias no sean estadísticamente significativas o empeoren energía/latencia en el caso de FP16. El contraste estadístico de la Pestaña 4 y las barras de la Pestaña 2 permiten filtrar esa diferencia práctica frente a la dominancia numérica estricta.

---

### Pestaña 2: `Energía, Latencia y Réplicas N=5`
Sirve para demostrar rigor experimental, magnitud del efecto, intervalos de confianza y estabilidad entre semillas.

* **Arriba izquierda — Barras de Energía (`J / 1000 inferencias`)** (`build_metric_bars_figure`):
  * Media $\pm$ intervalo de confianza del 95 % (*IC 95 %*) y etiqueta sobre cada barra con el nivel de significancia pareado (`*`, `**`, `***`, `n.s.`).
  * Código de color semántico: gris oscuro (`#334155`) para el *baseline*, verde azulado (`#0f766e`) para los óptimos de Pareto 3D, rojo (`#dc2626`) para variantes `FP16` (penalización por ausencia de *Tensor Cores* en la GTX 1650) y gris claro (`#94a3b8`) para el resto.
* **Arriba derecha — Barras de Latencia (`ms / muestra`)**:
  * Misma estructura y código de color aplicada al tiempo medio por muestra.
* **Abajo — Distribución entre las 5 semillas (`42–1024`)** (`build_seed_distribution_figure`):
  * Incluye un selector de **Métrica de réplicas (`N = 5`)** (`Energía (J / 1000 inf)`, `Latencia (ms / muestra)` o `Exactitud Top-1 (%)`) y un conmutador de **Modo de visualización**:
    * **`Paneles independientes (escala propia)`** *(por defecto)*: Muestra una cuadrícula de subgráficos (*small multiples*) con escala Y ajustada a cada tratamiento y desviación típica `σ` en su título, evitando que las diferencias de orden de magnitud (p. ej., `Quant FP16` frente a `Prune L2 50%`) aplasten los diagramas de caja. Cada panel sitúa las 5 semillas a la izquierda de la caja (`boxmean=True`) e identifica el número de semilla al pasar el ratón (*hover*).
    * **`Escala logarítmica compartida`**: Superpone todos los tratamientos en un único eje Y logarítmico para comparar directamente el rango entre técnicas manteniendo visibilidad sobre las semillas más bajas.

---

### Pestaña 3: `Amortización N* y Simulador CO₂e`
Traduce las mediciones de laboratorio en una decisión de despliegue en producción bajo criterios Green MLOps (responde al objetivo OE5/OE6).

* **Arriba — Curvas de Amortización Energética en escala log-log (`build_breakeven_figure`)**:
  * Representa la ecuación de energía total acumulada en el ciclo de vida tras aplicar la técnica:
    $$E_{\text{total}}(N) = \Delta E_{\text{opt}} + N \cdot e_{\text{inf}}$$
    donde $\Delta E_{\text{opt}}$ es el sobrecoste energético único de optimizar/*fine-tuning* y $e_{\text{inf}}$ es la energía por una inferencia.
  * El eje X recorre desde $N = 10^2$ hasta $N = 10^8$ predicciones acumuladas.
  * Las cruces (`×`) señalan el **punto de amortización $N^*$** donde la curva del modelo comprimido corta por debajo a la recta del *baseline*:
    * A partir de $N > N^*$, el modelo comprimido es **energéticamente rentable en neto**.
    * Si el modelo consume más en inferencia que el *baseline* (p. ej. `Quant FP16` en GTX 1650 o `INT8 Dinámico` en CPU), no existe cruce ($N^* = \infty$, nunca amortiza).
* **Abajo — Simulación de Escenario en Producción (`compute_production_simulation`)**:
  * Toma los valores de la barra lateral (`tratamiento`, `predicciones diarias`, `horizonte en días` e `I_red`) y muestra 4 métricas:
    1. **Ahorro neto de energía (`kWh` y `%`)**: Diferencia acumulada tras descontar $\Delta E_{\text{opt}}$. Puede ser negativo si el horizonte no alcanza todavía $N^*$.
    2. **Emisiones evitadas (`gCO₂e`)**: Conversión directa mediante `(net_saved_kwh * I_red)`.
    3. **Umbral $N^*$ (inferencias)**: Inferencias exactas necesarias para recuperar la inversión energética inicial (o `∞ (no amortiza)`).
    4. **Días para amortizar**: $N^* / \text{predicciones diarias}$ (o `—` si nunca amortiza).

---

### Pestaña 4: `Tablas Maestras y Contrastes`
Aporta trazabilidad cuantitativa completa y exportación directa de resultados auditables.

1. **`Tabla Maestra Agregada (N = 5)`**: Muestra las columnas clave para el dispositivo seleccionado (`treatment_name`, `top1_accuracy_mean`, `top1_accuracy_std`, `disk_size_mb`, `gflops`, `latency_ms_per_sample_mean`, `energy_per_1000_inferences_j_mean`, `energy_per_1000_inferences_j_std`, `delta_energy_per_1000_pct_mean`, `p_energy_rec`, `sig_energy`, `break_even_from_means`, `is_pareto_2d`, `is_pareto_3d`).
2. **Botón `Descargar Tabla Maestra CSV`**: Exporta el archivo completo `master_table_all.csv` (ambos escenarios, CUDA y CPU) para usarlo en hojas de cálculo o anexos de la memoria.
3. **`Contrastes de Hipótesis Pareados (Shapiro-Wilk + t-Student / Wilcoxon)`**: Muestra el resultado formal de las pruebas estadísticas comparando cada tratamiento contra el *baseline* semilla a semilla (p-valores, estadísticos y prueba recomendada según normalidad de las diferencias).

---

### Pestaña 5: `Síntesis de Hallazgos (TFM)`
Recoge de forma ejecutiva las tres tesis principales validadas con $N = 5$ semillas:

1. **Poda no estructurada vs. poda estructurada física en GPU**:
   * `prune_unstructured_l1_30/50` no producen ahorro energético estadísticamente significativo en GPU densa (`p = 0.067` y `p = 0.625`).
   * `prune_structured_l2_50` elimina filtros reales y logra **-75 %** en tamaño en disco y GFLOPs, **-47,5 %** de energía (`p = 0.00004`) y **-36,4 %** de latencia (`p < 0.00001`), amortizando su *fine-tuning* en `~2,41 M` de inferencias.
2. **Paradoja hardware de `FP16` (Tesla T4 vs. GTX 1650)**:
   * Mientras en Tesla T4 (con *Tensor Cores*) `FP16` ahorró un `-29,5 %` en la fase previa, en la GTX 1650 (Turing TU117 sin *Tensor Cores*) casi triplica la energía (**+192,1 %**, `p = 0.00002`) y la latencia (**+243,7 %**). Confirma que comprimir sin alinear el formato con la microarquitectura objetivo puede empeorar la sostenibilidad.
3. **Superioridad de `INT8` estático y modelos híbridos en CPU/Edge**:
   * `quant_int8_dynamic` no beneficia a redes convolucionales (`+1,3 %`, `p = 0.198`).
   * `quant_int8_static` reduce **4×** el tamaño (`10,78 MB`), ahorra **-66,8 %** de energía (`p < 0.00001`) y amortiza casi de inmediato (**~1.235 inferencias**).
   * `hybrid_prune50_int8_static` en CPU (`29,63 J/1000 inf`, `2,75 MB`, `0,790 ms`) consume un **34,3 % menos energía** que `baseline_fp32` en la GPU dedicada (`45,12 J/1000 inf`).

---

## 5. Guion Sugerido de Presentación en Vivo (3 Minutos)

1. **Apertura y contexto (20 s)**: Mostrar el título y subtítulo del dashboard explicando el diseño experimental ($N = 5$ semillas independientes sobre ResNet-18/CIFAR-10, comparando un escenario GPU local GTX 1650 y un escenario CPU/Edge Ryzen 5 5600H).
2. **KPIs y Frontera de Pareto en GPU (50 s)**: En `GPU CUDA`, señalar el máximo ahorro (`47.5%`), abrir la **Pestaña 1** y mostrar en el Pareto 2D/3D por qué la poda estructurada (`Prune L2 30%` y `50%`) avanza hacia la esquina óptima mientras la poda no estructurada (`L1`) apenas se mueve y `Quant FP16` se dispara hacia la derecha (paradoja hardware).
3. **Evidencia estadística N=5 (40 s)**: Pasar a la **Pestaña 2** para mostrar las barras rojas de `FP16` (+192,1 %) frente a las barras verde azuladas de poda estructurada (`***`) y la baja varianza en los *boxplots* de las 5 semillas.
4. **Cambio a CPU / Edge y hallazgo híbrido (40 s)**: Cambiar en la barra lateral a `CPU / Edge (Ryzen 5 5600H)`. Señalar el KPI fijo (`-34.3% energía` vs GPU base) y la línea azul punteada de referencia en la **Pestaña 1**: demostrar que `Prune 50% + INT8` en CPU (`2.75 MB`, `29.63 J/1000 inf`) supera energéticamente al modelo original en GPU dedicada.
5. **Amortización $N^*$ y simulador CO₂e (30 s)**: Abrir la **Pestaña 3**, mostrar las curvas log-log y el cruce de amortización (`N* ≈ 1.235` en `INT8 Estático`, frente a `N* ≈ 2,16×10^5` en `Prune 50% + INT8`), y mover el volumen diario de predicciones o el horizonte temporal para demostrar cómo el dashboard convierte métricas de laboratorio en una herramienta práctica de decisión Green MLOps.
