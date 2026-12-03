# ReviewGuard AI — Motor Multimodal de Triaje de Reseñas y Riesgo de Churn

**ReviewGuard AI** es un motor multimodal de Inteligencia Artificial diseñado para e-commerce y retail que clasifica reseñas de clientes en tiempo real para detectar **riesgo crítico de churn** (`stars <= 2.0`), combinando procesamiento de lenguaje natural (NLP mediante CNN 1D) con señales tabulares de contexto operativo, reputación histórica del negocio, estacionalidad y meteorología diaria real (**Open-Meteo Archive API**).

El mismo modelo entrenado en Python con **Keras 3 / TensorFlow** se exporta a **TensorFlow.js GraphModel** (`web/model/`) junto con el contrato determinista de preprocesamiento (`web/model/preprocessing_config.json`), ejecutándose **100% client-side en el navegador** (compatible con GitHub Pages) con paridad numérica exacta Python ↔ JavaScript y generación de payloads JSON listos para automatización en **n8n**.

---

## Arquitectura del Sistema

```mermaid
flowchart TD
    A["Yelp Open Dataset<br/>data/raw/business + review JSONL"] -->|"Streaming yield<br/>(Ciudad: Philadelphia)"| C["ETL Pipeline<br/>src/procesamiento/etl_pipeline.py"]
    B["Open-Meteo Archive API<br/>(httpx AsyncClient + Semaphore + tenacity)"] -->|"5,070 días clima real<br/>(2005–2019)"| C

    C -->|"Pandas + NumPy vectorizado<br/>+ SVD manual (np.linalg.svd)"| D["Dataset Enriquecido<br/>data/processed/reviews_enriquecidas.parquet<br/>(40,000 reseñas)"]
    C -->|"Muestra real estratificada"| E["data/sample_data.parquet<br/>(300 filas reales)"]

    D -->|"Split estratificado 70/15/15<br/>(Zero Data Leakage)"| F["Entrenamiento Multimodal<br/>src/modelos/entrenamiento.py"]
    F -->|"Fit vocab + scaler + SVD<br/>SOLO en Train"| G["web/model/preprocessing_config.json"]
    F -->|"Rama Texto int32 (Conv1D)<br/>+ Rama Tabular float32 (Residual MLP)"| H["Modelos Exportados<br/>models/reviewguard.keras<br/>models/saved_model/"]
    F --> I["Curvas de Entrenamiento<br/>docs/curvas_entrenamiento.png"]

    H -->|"src/modelos/exportar_tfjs.py"| J["TensorFlow.js GraphModel<br/>web/model/model.json + .bin (2.67 MB)"]
    G --> K["Web App GitHub Pages<br/>web/index.html + app.js + styles.css"]
    J --> K
    K -->|"tf.tidy() + .dispose()<br/>Monitor VRAM en vivo"| L["Diagnóstico de Riesgo +<br/>Payload JSON Webhook n8n"]
```

---

## Estructura del Repositorio

```text
reviewguard-ai/
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                             # Ignorado en Git (Yelp JSONL reales)
│   ├── processed/                       # Ignorado en Git (Parquet completo)
│   └── sample_data.parquet              # Muestra real estratificada (300 filas)
├── docs/
│   ├── diagnostico_entorno.json         # Inventario hardware/librerías
│   └── curvas_entrenamiento.png         # Loss y ROC-AUC Train vs Val
├── models/                              # Ignorado en Git (.keras y SavedModel)
├── src/
│   ├── config.py                        # Constantes, rutas e hiperparámetros
│   ├── diagnostico_entorno.py           # Detección CUDA/MPS/CPU y versiones
│   ├── ingesta/
│   │   ├── esquemas.py                  # Validación Pydantic v2 + @field_validator
│   │   └── cliente_api.py               # Cliente asíncrono Open-Meteo resiliente
│   ├── procesamiento/
│   │   └── etl_pipeline.py              # Streaming ETL, Pandas, NumPy SVD y JSON parity
│   └── modelos/
│       ├── arquitectura.py              # Red multimodal Keras 3 Functional API
│       ├── entrenamiento.py             # Entrenamiento sin leakage + métricas + curvas
│       └── exportar_tfjs.py             # Conversión SavedModel -> TF.js GraphModel
├── tests/
│   ├── conftest.py                      # Fixtures aisladas (session + tmp_path)
│   ├── test_ingesta.py                  # Tests Pydantic y mocks HTTP 429/503/Timeout
│   ├── test_etl.py                      # Tests streaming, cero SettingWithCopyWarning y SVD
│   └── test_modelos.py                  # Tests shapes, isfinite, determinismo y TF.js
└── web/
    ├── index.html                       # Dashboard de triaje GitHub Pages
    ├── styles.css                       # UI oscura responsive
    ├── app.js                           # Preprocesamiento parity + TF.js + monitor VRAM + n8n
    └── model/
        ├── model.json                   # Grafo TensorFlow.js exportado
        ├── group1-shard1of1.bin         # Pesos binarios del modelo entrenado
        └── preprocessing_config.json    # Vocabulario, scaler y matriz SVD
```

---

## Instalación y Entorno

### Requisitos Previos
- Python `3.10` (recomendado entorno Conda dedicado `ia_proyecto_final`).
- Archivos reales del **Yelp Open Dataset** ubicados en `data/raw/`:
  - `data/raw/yelp_academic_dataset_business.json`
  - `data/raw/yelp_academic_dataset_review.json`

### Instalación de Dependencias

```bash
conda create -n ia_proyecto_final python=3.10 -y
conda activate ia_proyecto_final
pip install -r requirements.txt
```

> **Nota para exportación a TensorFlow.js en Windows (sin alterar `tensorflow==2.17.1` ni `numpy==1.26.4`):**
> ```bash
> pip install --no-deps tensorflowjs==4.22.0 tensorflow-hub==0.16.1 tf-keras==2.17.0
> ```

---

## Variables de Entorno

Copia `.env.example` a `.env` si deseas sobreescribir valores por defecto:

| Variable | Valor por Defecto | Descripción |
|---|---|---|
| `REVIEWGUARD_TARGET_CITY` | `Philadelphia` | Ciudad de alto volumen filtrada en el ETL streaming |
| `REVIEWGUARD_MAX_REVIEWS` | `40000` | Máximo de reseñas reales extraídas (rango recomendado 30k–50k) |
| `REVIEWGUARD_RANDOM_SEED` | `42` | Semilla determinista global (Python, NumPy, TensorFlow) |
| `OPEN_METEO_ARCHIVE_URL` | `https://archive-api.open-meteo.com/v1/archive` | Endpoint histórico meteorológico |
| `OPEN_METEO_MAX_CONCURRENCY` | `4` | Límite de concurrencia `asyncio.Semaphore` |
| `OPEN_METEO_TIMEOUT_SECONDS` | `30.0` | Timeout HTTP por bloque anual |
| `REVIEWGUARD_EPOCHS` | `15` | Épocas máximas de entrenamiento (con `EarlyStopping`) |
| `REVIEWGUARD_BATCH_SIZE` | `128` | Tamaño de mini-lote |
| `REVIEWGUARD_LEARNING_RATE` | `0.001` | Tasa de aprendizaje inicial de Adam |

---

## Comandos de Ejecución y Calidad

```bash
# 1. Diagnóstico de entorno y hardware -> docs/diagnostico_entorno.json
python src/diagnostico_entorno.py

# 2. Pipeline ETL real (Yelp Open Dataset + Open-Meteo Archive API)
python src/procesamiento/etl_pipeline.py

# 3. Entrenamiento multimodal sin data leakage + curvas + SavedModel
python src/modelos/entrenamiento.py

# 4. Exportación de models/saved_model -> web/model/ (TF.js GraphModel)
python src/modelos/exportar_tfjs.py

# 5. Verificación estricta de tipos (0 errores)
mypy src/

# 6. Suite de pruebas unitarias e integración con cobertura
pytest

# 7. Servir la aplicación web localmente (o desplegar web/ en GitHub Pages)
python -m http.server -d web 8080
```

---

## Paridad Numérica Python ↔ JavaScript

Para evitar capas incompatibles con TensorFlow.js (`TextVectorization` / `StringLookup`), todo el preprocesamiento se ejecuta fuera del grafo con exactamente la misma especificación serializada en `web/model/preprocessing_config.json`:

1. **Rama Textual (`text_input`, `int32`, shape `(N, 128)`):** minúsculas + regex `[a-z0-9']+`, mapeo determinista contra `word_index` (`<PAD>=0`, `<OOV>=1`) y post-padding/truncado a 128 tokens.
2. **Rama Tabular + SVD (`tabular_input`, `float32`, shape `(N, 18)`):** 15 variables reales (rating y volumen log del negocio, votos `useful/funny/cool`, estadísticas de longitud/exclamaciones/mayúsculas, estacionalidad cíclica `sin/cos` + fin de semana, temperatura/precipitación/viento diario de Open-Meteo) estandarizadas con `scaler_mean`/`scaler_std` de *train*, concatenadas con 3 componentes principales proyectadas manualmente vía `z @ svd_components.T` (calculadas con `np.linalg.svd` y `np.linalg.norm`).
3. **Gestión de VRAM en Navegador:** cada inferencia en `web/app.js` encapsula tensores en `tf.tidy()` (con fallback `executeAsync` + `.dispose()` en bloque `finally`) y monitoriza en vivo `tf.memory().numTensors` y `tf.memory().numBytes`.

---

## Métricas Reales Obtenidas (Yelp Philadelphia + Open-Meteo)

Entrenado exclusivamente sobre **40,000 reseñas reales** de **Philadelphia** (`14,577` negocios filtrados, `5,070` días de clima histórico real de Open-Meteo entre 2005-08-12 y 2019-06-29, tasa de clase positiva `riesgo_critico = 17.24%`), con división estratificada **28,000 Train / 6,000 Val / 6,000 Test** y preprocesamiento ajustado exclusivamente sobre *Train*:

| Métrica (Conjunto Test Held-Out, N = 6,000) | Valor |
|---|---|
| **ROC-AUC** | **0.9568** |
| **Precision** | **0.7336** |
| **Recall** | **0.7903** |
| **F1-Score** | **0.7609** |
| **Mejor Época (`EarlyStopping` + `restore_best_weights`)** | **Época 3** (`val_auc = 0.9553`, `val_loss = 0.2036`) |
| **Varianza Explicada SVD (Top-3 Componentes)** | **42.99%** (`18.17%`, `13.96%`, `10.86%`) |
| **Tamaño Exportado TF.js (`web/model/`)** | **2.67 MB** (`model.json` + `group1-shard1of1.bin`) |

![Curvas de Entrenamiento ReviewGuard AI](docs/curvas_entrenamiento.png)
