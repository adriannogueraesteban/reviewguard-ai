/**
 * ReviewGuard AI — Client-Side Multimodal Inference Engine (TensorFlow.js)
 *
 * Guarantees exact numerical parity with Python preprocessing:
 *   1. Regex tokenization matching src/config.py (TOKEN_REGEX_PATTERN)
 *   2. Deterministic vocabulary lookup + post-padding/truncation to max_seq_len (int32)
 *   3. Exact 15 raw tabular features + z-score standardization + manual SVD projection (float32)
 *   4. Strict VRAM management via tf.tidy() and explicit .dispose()
 */

const MODEL_URL = "./model/model.json";
const CONFIG_URL = "./model/preprocessing_config.json";

/**
 * 3 real Yelp Philadelphia review presets (populated from real Yelp Open Dataset).
 * Each preset mirrors authentic customer text, business context, and daily weather.
 */
const REAL_EXAMPLES = [
  {
    label: "Ejemplo 1 · Crítico (1★ real)",
    text: "Not good for delivery. Food was cold and soggy. I ordered the salmon bento and stir fry soft shell crab. Horrible. Threw most of it away. Now looking for something else for dinner.",
    businessStars: 4.0,
    businessReviewCount: 209,
    reviewDate: "2017-12-31",
    useful: 1,
    funny: 0,
    cool: 0,
    temp: -8.0,
    precip: 0.1,
    wind: 18.9,
  },
  {
    label: "Ejemplo 2 · Mixto (3★ real)",
    text: "Greek to its core. Nice atmosphere. Full and bustling. Service a little harried and inconsistent. After great hummus I came to find that, as I was eating my appetizers and entrees, I just really don't like greek food that much. Not a knock on the restaurant, maybe more so my taste buds. Flat face.",
    businessStars: 4.5,
    businessReviewCount: 579,
    reviewDate: "2011-07-05",
    useful: 0,
    funny: 0,
    cool: 0,
    temp: 26.8,
    precip: 0.0,
    wind: 11.5,
  },
  {
    label: "Ejemplo 3 · Positivo (5★ real)",
    text: "This is a wonderful spot for lunch! The service is great, and the portions are just right. Our server checked in with everyone, and seemed glad to be there. The hot chicken sandwich was divine!!! I loved the people-watching, too, on that busy corner.",
    businessStars: 4.0,
    businessReviewCount: 166,
    reviewDate: "2017-05-27",
    useful: 0,
    funny: 0,
    cool: 0,
    temp: 18.7,
    precip: 0.9,
    wind: 16.6,
  },
];

let graphModel = null;
let prepConfig = null;
let textInputKey = "text_input";
let tabularInputKey = "tabular_input";
let lastN8nPayload = null;

const dom = {
  statusDot: document.querySelector("#model-status .dot"),
  statusText: document.getElementById("model-status-text"),
  form: document.getElementById("triage-form"),
  reviewText: document.getElementById("review-text"),
  businessStars: document.getElementById("business-stars"),
  businessReviewCount: document.getElementById("business-review-count"),
  reviewDate: document.getElementById("review-date"),
  votesUseful: document.getElementById("votes-useful"),
  votesFunny: document.getElementById("votes-funny"),
  votesCool: document.getElementById("votes-cool"),
  weatherTemp: document.getElementById("weather-temp"),
  weatherPrecip: document.getElementById("weather-precip"),
  weatherWind: document.getElementById("weather-wind"),
  btnAnalyze: document.getElementById("btn-analyze"),
  btnStressGc: document.getElementById("btn-stress-gc"),
  btnCopyJson: document.getElementById("btn-copy-json"),
  statChars: document.getElementById("stat-chars"),
  statTokens: document.getElementById("stat-tokens"),
  statExcl: document.getElementById("stat-excl"),
  statUpper: document.getElementById("stat-upper"),
  riskBadge: document.getElementById("risk-badge"),
  riskScore: document.getElementById("risk-score"),
  riskMeter: document.getElementById("risk-meter"),
  riskCaption: document.getElementById("risk-caption"),
  kpiLatency: document.getElementById("kpi-latency"),
  kpiThreshold: document.getElementById("kpi-threshold"),
  kpiSla: document.getElementById("kpi-sla"),
  tfBackend: document.getElementById("tf-backend"),
  memTensors: document.getElementById("mem-tensors"),
  memBytes: document.getElementById("mem-bytes"),
  memDelta: document.getElementById("mem-delta"),
  n8nPayload: document.getElementById("n8n-payload"),
  configSummary: document.getElementById("config-summary"),
};

/**
 * Tokenize raw review text identically to Python's re.findall(r"[a-z0-9']+", texto.lower()).
 * @param {string} text
 * @param {string} regexPattern
 * @returns {string[]}
 */
function tokenizeText(text, regexPattern) {
  const regex = new RegExp(regexPattern, "g");
  return text.toLowerCase().match(regex) || [];
}

/**
 * Encode review text into a fixed-length Int32Array of shape [max_seq_len].
 * @param {string} text
 * @param {object} config
 * @returns {Int32Array}
 */
function encodeTextSequence(text, config) {
  const tokens = tokenizeText(text, config.token_regex).slice(0, config.max_seq_len);
  const seq = new Int32Array(config.max_seq_len);
  seq.fill(config.pad_token_id);

  const vocab = config.word_index;
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    seq[i] = Object.prototype.hasOwnProperty.call(vocab, tok)
      ? vocab[tok]
      : config.oov_token_id;
  }
  return seq;
}

/**
 * Compute text statistics with exact parity against src/procesamiento/etl_pipeline.py.
 * @param {string} text
 * @param {string} regexPattern
 */
function computeTextStats(text, regexPattern) {
  const normalized = text.trim().replace(/\s+/g, " ");
  const charLen = normalized.length;
  const safeCharLen = Math.max(charLen, 1);
  const tokens = tokenizeText(normalized, regexPattern);
  const exclMatches = normalized.match(/!/g);
  const upperMatches = normalized.match(/\p{Lu}/gu);

  const exclCount = exclMatches ? exclMatches.length : 0;
  const upperCount = upperMatches ? upperMatches.length : 0;

  return {
    normalizedText: normalized,
    charLen,
    wordCount: tokens.length,
    exclamationRatio: exclCount / safeCharLen,
    uppercaseRatio: upperCount / safeCharLen,
  };
}

/**
 * Build raw 15-element tabular vector matching RAW_TABULAR_FEATURES order in Python,
 * then apply z-score standardization and truncated SVD projection -> Float32Array(18).
 * @param {string} text
 * @param {object} ctx
 * @param {object} config
 * @returns {{ vector: Float32Array, stats: object }}
 */
function buildStandardizedTabularVector(text, ctx, config) {
  const stats = computeTextStats(text, config.token_regex);

  const parts = (ctx.reviewDate || "2021-01-01").split("-").map(Number);
  const year = parts[0] || 2021;
  const month = parts[1] || 1;
  const day = parts[2] || 1;
  const utcDate = new Date(Date.UTC(year, month - 1, day));
  const jsDay = utcDate.getUTCDay(); // 0=Sun, 6=Sat
  const isWeekend = jsDay === 0 || jsDay === 6 ? 1.0 : 0.0;
  const angle = (2.0 * Math.PI * month) / 12.0;

  // Exact order of RAW_TABULAR_FEATURES in src/config.py
  const rawFeatures = [
    Number(ctx.businessStars),
    Math.log1p(Math.max(0, Number(ctx.businessReviewCount))),
    Math.log1p(Math.max(0, Number(ctx.useful))),
    Math.log1p(Math.max(0, Number(ctx.funny))),
    Math.log1p(Math.max(0, Number(ctx.cool))),
    Math.log1p(stats.charLen),
    Math.log1p(stats.wordCount),
    stats.exclamationRatio,
    stats.uppercaseRatio,
    isWeekend,
    Math.sin(angle),
    Math.cos(angle),
    Number(ctx.temp),
    Number(ctx.precip),
    Number(ctx.wind),
  ];

  const means = config.scaler_mean;
  const stds = config.scaler_std;
  const svdComponents = config.svd_components;

  const standardized = new Array(rawFeatures.length);
  for (let i = 0; i < rawFeatures.length; i += 1) {
    standardized[i] = (rawFeatures[i] - means[i]) / stds[i];
  }

  const svdProjected = new Array(svdComponents.length);
  for (let c = 0; c < svdComponents.length; c += 1) {
    const row = svdComponents[c];
    let dot = 0.0;
    for (let j = 0; j < standardized.length; j += 1) {
      dot += standardized[j] * row[j];
    }
    svdProjected[c] = dot;
  }

  const combined = Float32Array.from([...standardized, ...svdProjected]);
  return { vector: combined, stats };
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function updateMemoryPanel(tensorDelta = 0) {
  if (typeof tf === "undefined") return;
  const mem = tf.memory();
  dom.memTensors.textContent = String(mem.numTensors);
  dom.memBytes.textContent = formatBytes(mem.numBytes);
  dom.memDelta.textContent = `${tensorDelta >= 0 ? "+" : ""}${tensorDelta} tensores`;
  dom.tfBackend.textContent = `Backend: ${tf.getBackend()}`;
}

function resolveModelInputKeys(model) {
  if (!model || !Array.isArray(model.inputs)) return;
  for (const inp of model.inputs) {
    const name = String(inp.name || "");
    if (name.includes("text")) {
      textInputKey = name;
    } else if (name.includes("tabular")) {
      tabularInputKey = name;
    }
  }
}

function parseSafeFloat(val, fallback) {
  const parsed = parseFloat(val);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function parseSafeInt(val, fallback) {
  const parsed = parseInt(val, 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function readFormContext() {
  return {
    text: dom.reviewText.value,
    businessStars: parseSafeFloat(dom.businessStars.value, 3.5),
    businessReviewCount: parseSafeInt(dom.businessReviewCount.value, 0),
    reviewDate: dom.reviewDate.value || "2021-01-01",
    useful: parseSafeInt(dom.votesUseful.value, 0),
    funny: parseSafeInt(dom.votesFunny.value, 0),
    cool: parseSafeInt(dom.votesCool.value, 0),
    temp: parseSafeFloat(dom.weatherTemp.value, 15.0),
    precip: parseSafeFloat(dom.weatherPrecip.value, 0.0),
    wind: parseSafeFloat(dom.weatherWind.value, 12.0),
  };
}

function validateFormContext(ctx) {
  if (ctx.text.trim().length < 3) {
    return "El texto de la reseña debe tener al menos 3 caracteres.";
  }
  if (!Number.isFinite(ctx.businessStars) || ctx.businessStars < 1.0 || ctx.businessStars > 5.0) {
    return "El rating histórico del negocio debe estar entre 1.0 y 5.0.";
  }
  if (
    ctx.businessReviewCount < 0 ||
    ctx.useful < 0 ||
    ctx.funny < 0 ||
    ctx.cool < 0 ||
    ctx.precip < 0 ||
    ctx.wind < 0
  ) {
    return "Los contadores de reseñas/votos, precipitación y viento deben ser >= 0.";
  }
  return null;
}

function renderValidationError(message) {
  dom.riskBadge.textContent = "Error de Validación";
  dom.riskBadge.className = "badge critical";
  dom.riskCaption.textContent = message;
}

function updateTextTelemetryLive() {
  const pattern = prepConfig ? prepConfig.token_regex : "[a-z0-9']+";
  const stats = computeTextStats(dom.reviewText.value, pattern);
  dom.statChars.textContent = String(stats.charLen);
  dom.statTokens.textContent = String(stats.wordCount);
  dom.statExcl.textContent = `${(stats.exclamationRatio * 100).toFixed(1)}%`;
  dom.statUpper.textContent = `${(stats.uppercaseRatio * 100).toFixed(1)}%`;
}

/**
 * Execute multimodal inference strictly managing GPU/CPU tensors via tf.tidy() and .dispose().
 * @param {object} ctx
 * @returns {Promise<{ probability: number, latencyMs: number, tensorDelta: number, stats: object }>}
 */
async function runMultimodalInference(ctx) {
  const tensorsBefore = tf.memory().numTensors;
  const t0 = performance.now();

  const seq = encodeTextSequence(ctx.text, prepConfig);
  const { vector: tabVec, stats } = buildStandardizedTabularVector(ctx.text, ctx, prepConfig);

  let probability = 0.0;
  let textTensor = null;
  let tabTensor = null;
  let outputTensor = null;

  try {
    // Synchronous tf.tidy() path for pure static graphs; fallback to executeAsync with explicit dispose()
    const syncResult = tf.tidy(() => {
      const tText = tf.tensor2d(seq, [1, prepConfig.max_seq_len], "int32");
      const tTab = tf.tensor2d(tabVec, [1, tabVec.length], "float32");
      const feed = {
        [textInputKey]: tText,
        [tabularInputKey]: tTab,
      };
      const out = graphModel.execute(feed);
      const primary = Array.isArray(out) ? out[0] : out;
      return primary.dataSync()[0];
    });
    probability = Number(syncResult);
  } catch (_syncErr) {
    try {
      textTensor = tf.tensor2d(seq, [1, prepConfig.max_seq_len], "int32");
      tabTensor = tf.tensor2d(tabVec, [1, tabVec.length], "float32");
      const feed = {
        [textInputKey]: textTensor,
        [tabularInputKey]: tabTensor,
      };
      const out = await graphModel.executeAsync(feed);
      outputTensor = Array.isArray(out) ? out[0] : out;
      const values = await outputTensor.data();
      probability = Number(values[0]);
      if (Array.isArray(out)) {
        out.slice(1).forEach((extra) => extra.dispose());
      }
    } finally {
      if (textTensor) textTensor.dispose();
      if (tabTensor) tabTensor.dispose();
      if (outputTensor) outputTensor.dispose();
    }
  }

  const latencyMs = performance.now() - t0;
  const tensorsAfter = tf.memory().numTensors;
  const tensorDelta = tensorsAfter - tensorsBefore;

  return { probability, latencyMs, tensorDelta, stats };
}

function classifyPriority(probability, threshold) {
  if (probability >= Math.max(threshold, 0.72)) {
    return {
      tier: "CRITICAL",
      badgeText: "Riesgo Crítico",
      badgeClass: "critical",
      sla: "Escalar < 2h",
      action: "trigger_retention_agent_and_refund_review",
      caption: "Alta probabilidad de reseña crítica (≤ 2★) y fuga inminente. Activar protocolo de retención.",
    };
  }
  if (probability >= threshold) {
    return {
      tier: "HIGH",
      badgeText: "Riesgo Elevado",
      badgeClass: "warning",
      sla: "Revisar < 12h",
      action: "queue_cx_supervisor_followup",
      caption: "Riesgo por encima del umbral operativo. Se recomienda seguimiento proactivo de soporte.",
    };
  }
  return {
    tier: "LOW",
    badgeText: "Riesgo Bajo",
    badgeClass: "safe",
    sla: "Flujo Estándar",
    action: "log_feedback_and_thank_customer",
    caption: "Señal de satisfacción estable. Sin alerta crítica de churn detectada.",
  };
}

function buildN8nPayload(ctx, result, classification) {
  return {
    event: "reviewguard.triage.completed",
    timestamp_utc: new Date().toISOString(),
    model: {
      name: "reviewguard_multimodal_tfjs",
      version: prepConfig.version,
      runtime: `tfjs-${tf.getBackend()}`,
      decision_threshold: prepConfig.decision_threshold,
    },
    prediction: {
      churn_risk_probability: Number(result.probability.toFixed(6)),
      critical_risk_flag: result.probability >= prepConfig.decision_threshold,
      priority_tier: classification.tier,
      recommended_action: classification.action,
      sla_target: classification.sla,
      inference_latency_ms: Number(result.latencyMs.toFixed(2)),
    },
    review_context: {
      text_excerpt: result.stats.normalizedText.slice(0, 280),
      char_length: result.stats.charLen,
      token_count: result.stats.wordCount,
      review_date: ctx.reviewDate,
      business_stars: ctx.businessStars,
      business_review_count: ctx.businessReviewCount,
      weather: {
        temperature_2m_mean_c: ctx.temp,
        precipitation_sum_mm: ctx.precip,
        wind_speed_10m_max_kmh: ctx.wind,
      },
    },
  };
}

function renderInferenceResult(ctx, result) {
  const threshold = prepConfig.decision_threshold;
  const pct = Math.min(100, Math.max(0, result.probability * 100));
  const classification = classifyPriority(result.probability, threshold);

  dom.riskScore.textContent = `${pct.toFixed(1)}%`;
  dom.riskMeter.style.width = `${pct.toFixed(1)}%`;
  dom.riskBadge.textContent = classification.badgeText;
  dom.riskBadge.className = `badge ${classification.badgeClass}`;
  dom.riskCaption.textContent = classification.caption;
  dom.kpiLatency.textContent = `${result.latencyMs.toFixed(1)} ms`;
  dom.kpiThreshold.textContent = threshold.toFixed(2);
  dom.kpiSla.textContent = classification.sla;

  lastN8nPayload = buildN8nPayload(ctx, result, classification);
  dom.n8nPayload.textContent = JSON.stringify(lastN8nPayload, null, 2);
  updateMemoryPanel(result.tensorDelta);
}

function applyPreset(index) {
  const preset = REAL_EXAMPLES[index];
  if (!preset) return;
  dom.reviewText.value = preset.text;
  dom.businessStars.value = String(preset.businessStars);
  dom.businessReviewCount.value = String(preset.businessReviewCount);
  dom.reviewDate.value = preset.reviewDate;
  dom.votesUseful.value = String(preset.useful);
  dom.votesFunny.value = String(preset.funny);
  dom.votesCool.value = String(preset.cool);
  dom.weatherTemp.value = String(preset.temp);
  dom.weatherPrecip.value = String(preset.precip);
  dom.weatherWind.value = String(preset.wind);
  updateTextTelemetryLive();
}

async function initApp() {
  applyPreset(0);

  document.querySelectorAll(".btn-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-preset"));
      applyPreset(idx);
      if (graphModel && prepConfig) {
        dom.form.requestSubmit();
      }
    });
  });

  dom.reviewText.addEventListener("input", updateTextTelemetryLive);

  dom.btnCopyJson.addEventListener("click", async () => {
    const content = dom.n8nPayload.textContent || "";
    try {
      await navigator.clipboard.writeText(content);
      dom.btnCopyJson.textContent = "Copiado ✓";
      setTimeout(() => {
        dom.btnCopyJson.textContent = "Copiar JSON";
      }, 1800);
    } catch (_err) {
      dom.btnCopyJson.textContent = "Error al copiar";
    }
  });

  dom.form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!graphModel || !prepConfig) return;
    const ctx = readFormContext();
    const validationError = validateFormContext(ctx);
    if (validationError) {
      renderValidationError(validationError);
      return;
    }
    const result = await runMultimodalInference(ctx);
    renderInferenceResult(ctx, result);
  });

  dom.btnStressGc.addEventListener("click", async () => {
    if (!graphModel || !prepConfig) return;
    const ctx = readFormContext();
    const validationError = validateFormContext(ctx);
    if (validationError) {
      renderValidationError(validationError);
      return;
    }
    const startTensors = tf.memory().numTensors;
    let lastResult = null;
    for (let i = 0; i < 5; i += 1) {
      lastResult = await runMultimodalInference(ctx);
    }
    if (lastResult) {
      const totalDelta = tf.memory().numTensors - startTensors;
      renderInferenceResult(ctx, { ...lastResult, tensorDelta: totalDelta });
    }
  });

  try {
    await tf.ready();
    const [configResp, loadedModel] = await Promise.all([
      fetch(CONFIG_URL).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} al cargar preprocessing_config.json`);
        return r.json();
      }),
      tf.loadGraphModel(MODEL_URL),
    ]);

    prepConfig = configResp;
    graphModel = loadedModel;
    resolveModelInputKeys(graphModel);

    dom.statusDot.className = "dot ready";
    dom.statusText.textContent = "Modelo TF.js listo (100% local)";
    dom.btnAnalyze.disabled = false;
    dom.btnStressGc.disabled = false;
    dom.kpiThreshold.textContent = prepConfig.decision_threshold.toFixed(2);
    dom.configSummary.textContent =
      `Vocabulario: ${prepConfig.vocab_size} | Secuencia: ${prepConfig.max_seq_len} | Features Tabulares+SVD: ${prepConfig.all_tabular_features.length}`;

    updateTextTelemetryLive();
    updateMemoryPanel(0);

    // Warm-up + initial inference on Example 1
    const initialCtx = readFormContext();
    const initialResult = await runMultimodalInference(initialCtx);
    renderInferenceResult(initialCtx, initialResult);
  } catch (err) {
    dom.statusDot.className = "dot error";
    dom.statusText.textContent = "Error cargando modelo TF.js";
    dom.riskCaption.textContent = `No se pudo inicializar el modelo: ${err.message}. Sirve web/ vía HTTP (ej. python -m http.server -d web 8080).`;
    updateMemoryPanel(0);
  }
}

window.addEventListener("DOMContentLoaded", initApp);
