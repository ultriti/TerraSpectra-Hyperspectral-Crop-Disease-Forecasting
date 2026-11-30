/**
 * AdvancedAnalytics.jsx — Multi-section Advanced Analytics Dashboard
 * Covers: Dataset Overview, Spectral Analytics, PCA, Model Performance, Predictions, Training
 */
import { useState, useEffect } from "react";
import {
  BarChart2, Layers, Cpu, TrendingUp, RefreshCw,
  AlertTriangle, CheckCircle2, Activity, Zap, Database
} from "lucide-react";
import {
  fetchDataset,
  fetchSpectralSignature,
  fetchPcaMetadata,
  runPca,
  fetchModelComparison,
  fetchPredictionAnalytics,
  fetchPrediction,
  trainModel,
} from "../services/api";

// ─── SVG Sparkline Chart ────────────────────────────────────────────────────
function SpectralChart({ data = [], color = "#00f0ff", label = "" }) {
  if (!data || data.length === 0) return (
    <div className="flex items-center justify-center h-32 text-slate-500 text-sm">No data</div>
  );
  const maxY = Math.max(...data, 0.001);
  const minY = Math.min(...data);
  const range = maxY - minY || 0.001;
  const points = data
    .map((v, i) => `${(i / (data.length - 1)) * 98 + 1},${98 - ((v - minY) / range) * 90}`)
    .join(" ");
  return (
    <div className="relative w-full">
      {label && <p className="text-xs text-slate-400 mb-1">{label}</p>}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="w-full h-32"
        style={{ background: "rgba(15,23,42,0.6)", borderRadius: "8px" }}>
        {/* grid lines */}
        {[25, 50, 75].map(y => (
          <line key={y} x1="0" y1={y} x2="100" y2={y}
            stroke="rgba(100,116,139,0.2)" strokeWidth="0.5" />
        ))}
        <polyline points={points} fill="none" stroke={color}
          strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
        {/* fill under */}
        <polyline
          points={`1,98 ${points} 99,98`}
          fill={color} fillOpacity="0.08" stroke="none" />
      </svg>
    </div>
  );
}

// ─── Variance Bar ────────────────────────────────────────────────────────────
function VarianceBar({ label, value, cumulative }) {
  return (
    <div className="mb-3">
      <div className="flex justify-between text-xs text-slate-400 mb-1">
        <span>{label}</span>
        <span className="text-cyan-400">{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="h-2 rounded-full bg-slate-800">
        <div
          className="h-2 rounded-full bg-gradient-to-r from-cyan-500 to-emerald-500 transition-all"
          style={{ width: `${Math.min(value * 100, 100)}%` }}
        />
      </div>
      {cumulative !== undefined && (
        <div className="text-right text-xs text-slate-500 mt-0.5">
          Cumulative: {(cumulative * 100).toFixed(1)}%
        </div>
      )}
    </div>
  );
}

// ─── Model Card ──────────────────────────────────────────────────────────────
const MODEL_COLORS = {
  rf: "#00f0ff",
  "3dcnn": "#00ff88",
  vit: "#f59e0b",
  "cnn-transformer": "#a78bfa",
};

function ModelCard({ model, onTrain, training }) {
  const acc = model.accuracy ?? model.metrics?.accuracy ?? null;
  const prec = model.precision ?? model.metrics?.precision ?? null;
  const rec = model.recall ?? model.metrics?.recall ?? null;
  const f1 = model.f1 ?? model.metrics?.f1_score ?? null;
  const color = MODEL_COLORS[model.id?.toLowerCase()] || "#00f0ff";
  const fmt = (v) => v != null ? `${(v * 100).toFixed(1)}%` : "—";

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Cpu size={15} style={{ color }} />
          <span className="font-semibold text-white text-sm">{model.name ?? model.id}</span>
        </div>
        <span
          className="text-xs px-2 py-0.5 rounded-full border"
          style={{ color, borderColor: color, background: `${color}15` }}
        >
          {model.type ?? model.id?.toUpperCase()}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2">
        {[["Accuracy", fmt(acc), "#00f0ff"], ["Precision", fmt(prec), "#00ff88"],
          ["Recall", fmt(rec), "#00ff88"], ["F1", fmt(f1), "#f59e0b"]].map(([lbl, val, c]) => (
          <div key={lbl} className="rounded-xl bg-slate-800 px-3 py-2 text-center">
            <div className="text-xs text-slate-400">{lbl}</div>
            <div className="text-base font-bold" style={{ color: c }}>{val}</div>
          </div>
        ))}
      </div>

      <button
        onClick={() => onTrain(model.id)}
        disabled={training}
        className="mt-auto w-full rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs py-2 flex items-center justify-center gap-2 transition disabled:opacity-50"
      >
        {training ? <RefreshCw size={12} className="animate-spin" /> : <Zap size={12} />}
        {training ? "Training…" : "Trigger Training"}
      </button>
    </div>
  );
}

// ─── Section Wrapper ─────────────────────────────────────────────────────────
function Section({ icon: Icon, title, badge, children }) {
  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-950 shadow-lg shadow-black/30">
      <header className="border-b border-slate-800 px-6 py-4 flex items-center gap-3">
        <Icon size={18} className="text-cyan-400" />
        <h2 className="text-base font-semibold text-white">{title}</h2>
        {badge && (
          <span className="ml-auto text-xs px-2 py-0.5 rounded-full bg-emerald-900/40 text-emerald-400 border border-emerald-800">
            {badge}
          </span>
        )}
      </header>
      <div className="p-6">{children}</div>
    </section>
  );
}

function Spinner({ label }) {
  return (
    <div className="flex items-center gap-3 text-slate-400 text-sm py-6">
      <RefreshCw size={18} className="animate-spin text-cyan-400" />
      {label}
    </div>
  );
}

function ErrorBox({ msg }) {
  return (
    <div className="flex items-center gap-2 text-sm text-red-400 py-4">
      <AlertTriangle size={15} />
      <span>{msg}</span>
    </div>
  );
}

// ─── Main Page ───────────────────────────────────────────────────────────────
export default function AdvancedAnalytics() {
  const [dataset, setDataset] = useState(null);
  const [dsLoading, setDsLoading] = useState(true);
  const [dsError, setDsError] = useState(null);

  const [spectral, setSpectral] = useState(null);
  const [spectralLoading, setSpectralLoading] = useState(true);
  const [spectralError, setSpectralError] = useState(null);

  const [pca, setPca] = useState(null);
  const [pcaLoading, setPcaLoading] = useState(true);
  const [pcaError, setPcaError] = useState(null);
  const [pcaRunning, setPcaRunning] = useState(false);
  const [pcaMsg, setPcaMsg] = useState(null);

  const [comparison, setComparison] = useState(null);
  const [compLoading, setCompLoading] = useState(true);
  const [compError, setCompError] = useState(null);

  const [predAnalytics, setPredAnalytics] = useState(null);
  const [predLoading, setPredLoading] = useState(true);
  const [predError, setPredError] = useState(null);

  const [trainingMap, setTrainingMap] = useState({});

  useEffect(() => {
    // Dataset
    fetchDataset("demo").then(r => {
      setDsLoading(false);
      if (r.success) setDataset(r.data);
      else setDsError(r.error);
    });

    // Spectral
    fetchSpectralSignature().then(r => {
      setSpectralLoading(false);
      if (r.success) setSpectral(r.data);
      else setSpectralError(r.error);
    });

    // PCA
    fetchPcaMetadata().then(r => {
      setPcaLoading(false);
      if (r.success) setPca(r.data);
      else setPcaError(r.error);
    });

    // Model Comparison
    fetchModelComparison().then(r => {
      setCompLoading(false);
      if (r.success) setComparison(r.data);
      else {
        // Fallback to fetchPrediction
        setCompError(r.error);
      }
    });

    // Prediction Analytics
    fetchPredictionAnalytics().then(r => {
      setPredLoading(false);
      if (r.success) setPredAnalytics(r.data);
      else {
        fetchPrediction("latest").then(r2 => {
          if (r2.success) setPredAnalytics(r2.data);
          else setPredError(r.error);
        });
      }
    });
  }, []);

  const handleRunPca = async () => {
    setPcaRunning(true);
    setPcaMsg(null);
    const r = await runPca();
    if (r.success) {
      setPcaMsg("PCA completed successfully.");
      fetchPcaMetadata().then(r2 => { if (r2.success) setPca(r2.data); });
    } else {
      setPcaMsg(`PCA failed: ${r.error}`);
    }
    setPcaRunning(false);
  };

  const handleTrain = async (modelId) => {
    setTrainingMap(m => ({ ...m, [modelId]: true }));
    const r = await trainModel(modelId);
    setTrainingMap(m => ({ ...m, [modelId]: false }));
    if (!r.success) alert(`Training failed for ${modelId}: ${r.error}`);
  };

  // Derive 4 model cards (from comparison or fallback static)
  const FALLBACK_MODELS = [
    { id: "rf", name: "Random Forest", type: "Classical ML" },
    { id: "3dcnn", name: "3D-CNN", type: "Deep Learning" },
    { id: "vit", name: "Vision Transformer", type: "Transformer" },
    { id: "cnn-transformer", name: "CNN-Transformer", type: "Hybrid" },
  ];
  const models = comparison?.models ?? FALLBACK_MODELS;

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6">
      {/* Header */}
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">TerraSpectra</p>
          <h1 className="mt-1 text-3xl font-bold tracking-tight text-white">Advanced Analytics</h1>
          <p className="mt-1 text-sm text-slate-400">Spectral analysis, PCA, model benchmarks, and prediction insights</p>
        </div>
        <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300">
          Synthetic Demo Dataset
        </span>
      </header>

      {/* 1 — Dataset Overview */}
      <Section icon={Database} title="Dataset Overview" badge={dataset?.status ?? "—"}>
        {dsLoading && <Spinner label="Loading dataset metadata…" />}
        {dsError && <ErrorBox msg={dsError} />}
        {dataset && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              ["Shape", dataset.shape ? `${dataset.shape[0]}×${dataset.shape[1]}×${dataset.shape[2]}` : "100×100×30"],
              ["Spectral Bands", dataset.bands ?? 30],
              ["Total Pixels", (dataset.total_pixels ?? 10000).toLocaleString()],
              ["Dataset Type", dataset.type ?? "Synthetic"],
            ].map(([lbl, val]) => (
              <div key={lbl} className="rounded-xl bg-slate-800 p-4 text-center">
                <div className="text-xs text-slate-400 mb-1">{lbl}</div>
                <div className="text-lg font-bold text-cyan-400">{val}</div>
              </div>
            ))}
            {dataset.demo_notice && (
              <div className="col-span-2 md:col-span-4 flex items-center gap-2 text-xs text-amber-400 mt-2">
                <AlertTriangle size={13} />
                <span>{dataset.demo_notice}</span>
              </div>
            )}
          </div>
        )}
      </Section>

      {/* 2 — Spectral Analytics */}
      <Section icon={Activity} title="Spectral Signatures" badge="Wavelength Analysis">
        {spectralLoading && <Spinner label="Loading spectral data…" />}
        {spectralError && (
          <>
            <ErrorBox msg={spectralError} />
            <p className="text-xs text-slate-500 mt-2">Showing placeholder spectral profiles.</p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mt-4">
              <div>
                <SpectralChart
                  data={Array.from({ length: 30 }, (_, i) => 0.3 + 0.4 * Math.sin(i * 0.4))}
                  color="#00ff88"
                  label="Healthy Vegetation (simulated)"
                />
              </div>
              <div>
                <SpectralChart
                  data={Array.from({ length: 30 }, (_, i) => 0.1 + 0.15 * Math.sin(i * 0.4 + 1))}
                  color="#ef4444"
                  label="Stressed Vegetation (simulated)"
                />
              </div>
            </div>
          </>
        )}
        {spectral && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <SpectralChart
                data={spectral.healthy ?? spectral.healthy_spectrum ?? []}
                color="#00ff88"
                label={`Healthy Vegetation — ${spectral.wavelengths?.length ?? 0} bands`}
              />
            </div>
            <div>
              <SpectralChart
                data={spectral.stressed ?? spectral.stressed_spectrum ?? []}
                color="#ef4444"
                label={`Stressed Vegetation — ${spectral.wavelengths?.length ?? 0} bands`}
              />
            </div>
            <div className="col-span-1 md:col-span-2 flex items-center gap-6 text-xs text-slate-400 mt-2">
              <span className="flex items-center gap-2">
                <span className="w-4 h-0.5 bg-green-400 inline-block" />Healthy
              </span>
              <span className="flex items-center gap-2">
                <span className="w-4 h-0.5 bg-red-500 inline-block" />Stressed
              </span>
              <span className="ml-auto">Wavelength range: {spectral.wavelength_range ?? "400–900 nm"}</span>
            </div>
          </div>
        )}
      </Section>

      {/* 3 — PCA Analysis */}
      <Section icon={Layers} title="PCA Analysis" badge="Dimensionality Reduction">
        {pcaLoading && <Spinner label="Loading PCA metadata…" />}
        {pcaError && <ErrorBox msg={`${pcaError} — PCA may not have been run yet.`} />}
        {pca && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <div className="grid grid-cols-2 gap-3 mb-4">
                <div className="rounded-xl bg-slate-800 p-3 text-center">
                  <div className="text-xs text-slate-400">Components</div>
                  <div className="text-xl font-bold text-cyan-400">{pca.n_components ?? "—"}</div>
                </div>
                <div className="rounded-xl bg-slate-800 p-3 text-center">
                  <div className="text-xs text-slate-400">Total Variance</div>
                  <div className="text-xl font-bold text-emerald-400">
                    {pca.total_explained_variance != null
                      ? `${(pca.total_explained_variance * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>
              <div>
                {(pca.explained_variance ?? []).slice(0, 8).map((v, i) => (
                  <VarianceBar
                    key={i}
                    label={`PC${i + 1}`}
                    value={v}
                    cumulative={pca.cumulative_variance?.[i]}
                  />
                ))}
              </div>
            </div>
            <div className="flex flex-col gap-4">
              <SpectralChart
                data={pca.explained_variance ?? []}
                color="#a78bfa"
                label="Explained Variance per Component"
              />
            </div>
          </div>
        )}
        <div className="mt-4 flex items-center gap-3">
          <button
            onClick={handleRunPca}
            disabled={pcaRunning}
            className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-700 to-emerald-700 hover:from-cyan-600 hover:to-emerald-600 text-white text-sm px-5 py-2.5 transition disabled:opacity-50"
          >
            {pcaRunning ? <RefreshCw size={14} className="animate-spin" /> : <Zap size={14} />}
            {pcaRunning ? "Running PCA…" : "Run PCA"}
          </button>
          {pcaMsg && (
            <span className={`text-xs ${pcaMsg.includes("failed") ? "text-red-400" : "text-emerald-400"}`}>
              {pcaMsg}
            </span>
          )}
        </div>
      </Section>

      {/* 4 — Model Performance */}
      <Section icon={Cpu} title="Model Performance" badge="4 Models">
        {compLoading && <Spinner label="Loading model comparison…" />}
        {compError && (
          <div className="mb-4 flex items-center gap-2 text-amber-400 text-xs">
            <AlertTriangle size={13} />
            <span>Comparison endpoint unavailable — showing model cards with training controls.</span>
          </div>
        )}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {models.map(m => (
            <ModelCard
              key={m.id}
              model={m}
              onTrain={handleTrain}
              training={!!trainingMap[m.id]}
            />
          ))}
        </div>
      </Section>

      {/* 5 — Prediction Analytics */}
      <Section icon={TrendingUp} title="Prediction Analytics" badge="Latest Prediction">
        {predLoading && <Spinner label="Loading prediction analytics…" />}
        {predError && <ErrorBox msg={predError} />}
        {predAnalytics && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              ["Healthy Pixels", (predAnalytics.healthy_pixels ?? predAnalytics.healthy_count ?? "—").toLocaleString?.() ?? predAnalytics.healthy_pixels ?? "—", "#00ff88"],
              ["Stressed Pixels", (predAnalytics.stress_pixels ?? predAnalytics.stressed_count ?? "—").toLocaleString?.() ?? predAnalytics.stress_pixels ?? "—", "#ef4444"],
              ["Stress %", predAnalytics.stress_percentage != null ? `${predAnalytics.stress_percentage}%` : "—", "#f59e0b"],
              ["Avg Confidence", predAnalytics.average_confidence != null
                ? `${(predAnalytics.average_confidence * 100).toFixed(1)}%`
                : predAnalytics.average_stress_score != null
                ? `${(predAnalytics.average_stress_score * 100).toFixed(1)}%`
                : "—", "#a78bfa"],
            ].map(([lbl, val, color]) => (
              <div key={lbl} className="rounded-xl bg-slate-800 p-4 text-center">
                <div className="text-xs text-slate-400 mb-1">{lbl}</div>
                <div className="text-xl font-bold" style={{ color }}>{String(val)}</div>
              </div>
            ))}
            {predAnalytics.healthy_percentage != null && predAnalytics.stress_percentage != null && (
              <div className="col-span-2 md:col-span-4">
                <div className="text-xs text-slate-400 mb-2">Stress Distribution</div>
                <div className="h-3 rounded-full overflow-hidden flex">
                  <div
                    className="bg-emerald-500 transition-all"
                    style={{ width: `${predAnalytics.healthy_percentage}%` }}
                  />
                  <div
                    className="bg-red-500 transition-all"
                    style={{ width: `${predAnalytics.stress_percentage}%` }}
                  />
                </div>
                <div className="flex justify-between text-xs text-slate-500 mt-1">
                  <span>Healthy {predAnalytics.healthy_percentage}%</span>
                  <span>Stressed {predAnalytics.stress_percentage}%</span>
                </div>
              </div>
            )}
          </div>
        )}
      </Section>

      {/* 6 — Model Training */}
      <Section icon={Zap} title="Model Training" badge="Trigger Training">
        <p className="text-sm text-slate-400 mb-4">
          Trigger re-training for each model. The backend processes training asynchronously.
        </p>
        <div className="flex flex-wrap gap-3">
          {["rf", "3dcnn", "vit", "cnn-transformer"].map(modelId => (
            <button
              key={modelId}
              onClick={() => handleTrain(modelId)}
              disabled={!!trainingMap[modelId]}
              className="flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800 hover:bg-slate-700 text-white text-sm px-5 py-2.5 transition disabled:opacity-50"
            >
              {trainingMap[modelId]
                ? <RefreshCw size={14} className="animate-spin text-cyan-400" />
                : <Zap size={14} className="text-cyan-400" />}
              {trainingMap[modelId] ? `Training ${modelId}…` : `Train ${modelId.toUpperCase()}`}
            </button>
          ))}
        </div>
        <p className="text-xs text-slate-500 mt-3">
          ⚠️ Training on the synthetic demo dataset. Results may not reflect real-world performance.
        </p>
      </Section>
    </div>
  );
}
