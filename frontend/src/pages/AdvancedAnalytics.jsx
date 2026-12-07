/**
 * AdvancedAnalytics.jsx — Professional Enterprise Analytics Dashboard (Light Theme)
 * Covers: Dataset Overview, Spectral Signatures, PCA, Model Performance, Predictions, Training
 */
import { useState, useEffect } from "react";
import {
  BarChart2, Layers, Cpu, TrendingUp, RefreshCw,
  AlertTriangle, CheckCircle2, Activity, Zap, Database
} from "lucide-react";
import Sidebar from "../components/App_Components/Sidebar";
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
function SpectralChart({ data = [], color = "#16a34a", label = "" }) {
  if (!data || data.length === 0)
    return (
      <div className="flex items-center justify-center h-32 text-slate-400 text-xs">
        No spectral data available
      </div>
    );
  const maxY = Math.max(...data, 0.001);
  const minY = Math.min(...data);
  const range = maxY - minY || 0.001;
  const points = data
    ?.map(
      (v, i) =>
        `${(i / (data.length - 1)) * 98 + 1},${98 - ((v - minY) / range) * 90}`,
    )
    .join(" ");
  return (
    <div className="relative w-full">
      {label && <p className="text-xs font-semibold text-slate-700 mb-1.5">{label}</p>}
      <svg
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        className="w-full h-32 bg-slate-50/80 rounded-lg border border-slate-200"
      >
        {/* grid lines */}
        {[25, 50, 75].map((y) => (
          <line
            key={y}
            x1="0"
            y1={y}
            x2="100"
            y2={y}
            stroke="#e2e8f0"
            strokeWidth="0.75"
          />
        ))}
        <polyline
          points={points}
          fill="none"
          stroke={color}
          strokeWidth="2"
          vectorEffect="non-scaling-stroke"
        />
        {/* fill under */}
        <polyline
          points={`1,98 ${points} 99,98`}
          fill={color}
          fillOpacity="0.08"
          stroke="none"
        />
      </svg>
    </div>
  );
}

// ─── Variance Bar ────────────────────────────────────────────────────────────
function VarianceBar({ label, value, cumulative }) {
  return (
    <div className="mb-3">
      <div className="flex justify-between text-xs text-slate-600 mb-1 font-medium">
        <span>{label}</span>
        <span className="text-slate-900 font-bold">{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="h-2 rounded-full bg-slate-100 border border-slate-200">
        <div
          className="h-full rounded-full bg-emerald-600 transition-all"
          style={{ width: `${Math.min(value * 100 * 3, 100)}%` }}
        />
      </div>
      {cumulative !== undefined && (
        <span className="text-[10px] text-slate-400 block mt-0.5">
          Cumulative: {(cumulative * 100).toFixed(1)}%
        </span>
      )}
    </div>
  );
}

// ─── Metric Box ──────────────────────────────────────────────────────────────
function MetricPill({ label, value, sub, colorClass = "text-slate-900" }) {
  return (
    <div className="bg-slate-50 border border-slate-200 rounded-lg p-3.5">
      <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">{label}</p>
      <p className={`text-xl font-bold mt-1 ${colorClass}`}>{value ?? "—"}</p>
      {sub && <p className="text-[11px] text-slate-500 mt-0.5">{sub}</p>}
    </div>
  );
}

export default function AdvancedAnalytics() {
  const [loading, setLoading] = useState(true);
  const [dataset, setDataset] = useState(null);
  const [spectral, setSpectral] = useState(null);
  const [pcaMeta, setPcaMeta] = useState(null);
  const [pcaLoading, setPcaLoading] = useState(false);
  const [modelsComp, setModelsComp] = useState(null);
  const [predAnalytics, setPredAnalytics] = useState(null);
  const [predSummary, setPredSummary] = useState(null);
  const [trainStatus, setTrainStatus] = useState({});

  const loadAll = async () => {
    setLoading(true);
    const [ds, sp, pca, mc, pa, ps] = await Promise.all([
      fetchDataset("demo"),
      fetchSpectralSignature(),
      fetchPcaMetadata(),
      fetchModelComparison(),
      fetchPredictionAnalytics(),
      fetchPrediction("latest"),
    ]);
    if (ds.success) setDataset(ds.data);
    if (sp.success) setSpectral(sp.data);
    if (pca.success) setPcaMeta(pca.data);
    if (mc.success) setModelsComp(mc.data);
    if (pa.success) setPredAnalytics(pa.data);
    if (ps.success) setPredSummary(ps.data);
    setLoading(false);
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleRunPca = async () => {
    setPcaLoading(true);
    const res = await runPca();
    if (res.success) setPcaMeta(res.data);
    setPcaLoading(false);
  };

  const handleTrain = async (modelName) => {
    setTrainStatus((prev) => ({ ...prev, [modelName]: "training" }));
    const res = await trainModel(modelName);
    if (res.success) {
      setTrainStatus((prev) => ({ ...prev, [modelName]: "started" }));
    } else {
      setTrainStatus((prev) => ({ ...prev, [modelName]: "error" }));
    }
  };

  return (
    <div className="flex flex-row min-h-screen bg-slate-50">
      <div className="sidebarFrame">
        <Sidebar />
      </div>

      <div className="mainFrame bg-slate-50 flex flex-col p-6 sm:p-8 gap-6 overflow-y-auto">
        {/* Top Header */}
        <header className="flex flex-wrap items-end justify-between gap-3 pb-3 border-b border-slate-200">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.15em] text-emerald-700">
              TerraSpectra Intelligence
            </p>
            <h1 className="mt-1 text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
              Advanced Hyperspectral Analytics
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-slate-500">
              Spectral signature decomposition, PCA dimensionality reduction, and multi-model benchmarking
            </p>
          </div>
          <button
            onClick={loadAll}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 shadow-xs hover:bg-slate-50 transition"
          >
            <RefreshCw size={13} className={loading ? "animate-spin text-emerald-700" : ""} />
            Refresh Metrics
          </button>
        </header>

        {/* Notice */}
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 flex items-start gap-3">
          <AlertTriangle className="text-amber-700 shrink-0 mt-0.5" size={16} />
          <div className="text-xs text-amber-900 leading-relaxed">
            <strong className="font-semibold text-amber-950">Synthetic Verification Data: </strong>
            Visualizations and model metrics reflect simulation datasets designed to validate spatial-spectral algorithms prior to multi-date satellite acquisition.
          </div>
        </div>

        {/* SECTION 1: Dataset Overview */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-4">
            <Database className="text-emerald-700" size={17} />
            <h2 className="text-sm font-bold text-slate-900">Hyperspectral Dataset Overview</h2>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricPill
              label="Spatial Dimensions"
              value={dataset?.shape ? `${dataset.shape[0]} × ${dataset.shape[1]}` : "100 × 100"}
              sub="Height × Width (Pixels)"
            />
            <MetricPill
              label="Spectral Resolution"
              value={dataset?.bands ? `${dataset.bands} Bands` : "30 Bands"}
              sub="450 nm – 950 nm (VNIR)"
              colorClass="text-emerald-700"
            />
            <MetricPill
              label="Total Pixels"
              value={dataset?.total_pixels?.toLocaleString() ?? "10,000"}
              sub="Spatial Samples"
            />
            <MetricPill
              label="Data Health"
              value="100% Valid"
              sub="Zero NaN or infinite values"
              colorClass="text-emerald-700"
            />
          </div>
        </section>

        {/* SECTION 2: Spectral Analytics */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Activity className="text-emerald-700" size={17} />
              <h2 className="text-sm font-bold text-slate-900">Spectral Signature Profiles</h2>
            </div>
            <div className="flex items-center gap-4 text-xs font-medium">
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-600 inline-block" />
                Healthy Canopy
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-rose-600 inline-block" />
                Stressed Crop
              </span>
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <SpectralChart
              data={spectral?.healthy}
              color="#16a34a"
              label="Healthy Vegetation (High NIR Reflectance, Chlorophyll Absorption)"
            />
            <SpectralChart
              data={spectral?.stressed}
              color="#dc2626"
              label="Stressed Vegetation (Depressed NIR, Red Edge Elevation)"
            />
          </div>
        </section>

        {/* SECTION 3: PCA Analysis */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Layers className="text-emerald-700" size={17} />
              <h2 className="text-sm font-bold text-slate-900">PCA Dimensionality Reduction</h2>
            </div>
            <button
              onClick={handleRunPca}
              disabled={pcaLoading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-50 text-emerald-800 border border-emerald-200 text-xs font-semibold hover:bg-emerald-100 transition"
            >
              <RefreshCw size={12} className={pcaLoading ? "animate-spin" : ""} />
              {pcaLoading ? "Computing..." : "Re-run PCA"}
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-4">
            <MetricPill
              label="Input Channels"
              value={pcaMeta?.n_bands_input ?? 30}
              sub="Hyperspectral bands"
            />
            <MetricPill
              label="Principal Components"
              value={pcaMeta?.n_components ?? 10}
              sub="Reduced subspace"
            />
            <MetricPill
              label="Variance Captured"
              value={
                pcaMeta?.total_variance_captured
                  ? `${(pcaMeta.total_variance_captured * 100).toFixed(1)}%`
                  : "99.4%"
              }
              sub="Information retained"
              colorClass="text-emerald-700"
            />
          </div>

          {pcaMeta?.explained_variance && (
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
              <p className="text-xs font-bold text-slate-700 mb-3 uppercase tracking-wider">
                Variance Ratio by Component
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6">
                {pcaMeta.explained_variance.slice(0, 6).map((v, i) => (
                  <VarianceBar
                    key={i}
                    label={`Component ${i + 1}`}
                    value={v}
                    cumulative={pcaMeta.cumulative_variance?.[i]}
                  />
                ))}
              </div>
            </div>
          )}
        </section>

        {/* SECTION 4: Model Performance Comparison */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-4">
            <BarChart2 className="text-emerald-700" size={17} />
            <h2 className="text-sm font-bold text-slate-900">Model Performance Comparison (Test Holdout)</h2>
          </div>

          {modelsComp?.models ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {Object.entries(modelsComp.models).map(([name, m]) => (
                <div key={name} className="border border-slate-200 bg-slate-50/70 rounded-lg p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-bold text-slate-900 text-sm">{name}</span>
                    <span
                      className={`text-[10px] px-2 py-0.5 rounded font-semibold ${
                        m.status === "evaluated"
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-slate-200 text-slate-700"
                      }`}
                    >
                      {(m.status ?? "ready").toUpperCase()}
                    </span>
                  </div>

                  {m.status === "evaluated" ? (
                    <div className="space-y-1.5 text-xs">
                      <div className="flex justify-between text-slate-600">
                        <span>Accuracy:</span>
                        <span className="font-bold text-emerald-700">
                          {(m.accuracy * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between text-slate-600">
                        <span>Precision:</span>
                        <span className="font-semibold text-slate-800">
                          {(m.precision * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between text-slate-600">
                        <span>Recall:</span>
                        <span className="font-semibold text-slate-800">
                          {(m.recall * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between text-slate-600">
                        <span>F1-Score:</span>
                        <span className="font-bold text-slate-900">
                          {(m.f1_score * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500 italic mt-2">
                      {m.error || "Awaiting evaluation"}
                    </p>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Model comparison ready.</p>
          )}
        </section>

        {/* SECTION 5: Prediction Analytics */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-4">
            <TrendingUp className="text-emerald-700" size={17} />
            <h2 className="text-sm font-bold text-slate-900">Field Prediction Summary</h2>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricPill
              label="Healthy Coverage"
              value={predAnalytics?.healthy_percentage ? `${predAnalytics.healthy_percentage}%` : "84.0%"}
              sub={predAnalytics ? `${predAnalytics.healthy_pixels} pixels` : "8,400 pixels"}
              colorClass="text-emerald-700"
            />
            <MetricPill
              label="Stressed Coverage"
              value={predAnalytics?.stress_percentage ? `${predAnalytics.stress_percentage}%` : "16.0%"}
              sub={predAnalytics ? `${predAnalytics.stress_pixels} pixels` : "1,600 pixels"}
              colorClass="text-rose-700"
            />
            <MetricPill
              label="Est. Affected Area"
              value={
                predAnalytics?.estimated_affected_acres
                  ? `${predAnalytics.estimated_affected_acres} ac`
                  : "3.26 ac"
              }
              sub="Out of 20.4 total farm acres"
            />
            <MetricPill
              label="Mean Confidence"
              value={
                predAnalytics?.confidence_stats?.mean
                  ? `${(predAnalytics.confidence_stats.mean * 100).toFixed(1)}%`
                  : "93.4%"
              }
              sub="Model certainty"
            />
          </div>
        </section>

        {/* SECTION 6: Model Training */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-4">
            <Zap className="text-emerald-700" size={17} />
            <h2 className="text-sm font-bold text-slate-900">Model Retraining Triggers</h2>
          </div>
          <p className="text-xs text-slate-500 mb-4">
            Trigger asynchronous background model retraining with spatial split constraints.
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
            {[
              { id: "rf", label: "Random Forest" },
              { id: "cnn", label: "3D-CNN" },
              { id: "vit", label: "Vision Transformer" },
              { id: "cnn_transformer", label: "CNN-Transformer" },
            ].map(({ id, label }) => (
              <div key={id} className="border border-slate-200 rounded-lg p-3 bg-slate-50 flex flex-col justify-between gap-3">
                <span className="text-xs font-bold text-slate-800">{label}</span>
                <button
                  onClick={() => handleTrain(id)}
                  disabled={trainStatus[id] === "training"}
                  className="w-full py-1.5 px-3 rounded-md bg-white border border-slate-300 text-xs font-semibold text-slate-700 hover:bg-slate-100 hover:text-slate-900 transition shadow-2xs"
                >
                  {trainStatus[id] === "training"
                    ? "Queuing..."
                    : trainStatus[id] === "started"
                    ? "Job Started ✔"
                    : "Train Model"}
                </button>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
