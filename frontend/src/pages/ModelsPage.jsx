/**
 * ModelsPage.jsx — Model Selection & Four-Architecture Benchmark (Light Theme)
 * Shows available trained models and their performance metrics from the backend.
 */
import React, { useState, useEffect } from "react";
import { Link } from "react-router-dom";
import {
  Cpu, TrendingUp, RefreshCw, AlertTriangle,
  CheckCircle2, ArrowRight, BarChart2, ShieldCheck
} from "lucide-react";
import Sidebar from "../components/App_Components/Sidebar";
import { fetchModels, fetchModelMetrics, fetchModelComparison } from "../services/api";

function MetricBox({ label, value, colorClass = "text-slate-900" }) {
  return (
    <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 text-center">
      <span className="text-[10px] font-bold uppercase tracking-wider text-slate-500 block">{label}</span>
      <span className={`text-lg font-bold block mt-0.5 ${colorClass}`}>{value}</span>
    </div>
  );
}

function ConfusionMatrixView({ matrix, labels }) {
  if (!matrix) return null;
  return (
    <div className="mt-4 bg-slate-50 border border-slate-200 rounded-lg p-4">
      <div className="text-xs font-bold text-slate-700 mb-2 uppercase tracking-wider">Confusion Matrix</div>
      <div className="inline-grid gap-1.5 text-xs font-mono" style={{ gridTemplateColumns: `auto repeat(${labels.length}, minmax(70px, 1fr))` }}>
        <div className="p-2 text-slate-400 font-bold">Actual \ Pred</div>
        {labels.map((l, i) => (
          <div key={i} className="p-2 text-slate-700 font-bold text-center bg-slate-100 rounded">
            {l}
          </div>
        ))}
        {matrix.map((row, r) => (
          <React.Fragment key={`row-${r}`}>
            <div className="p-2 text-slate-700 font-bold bg-slate-100 rounded flex items-center">
              {labels[r]}
            </div>
            {row.map((val, c) => (
              <div
                key={`${r}-${c}`}
                className={`p-2.5 text-center rounded font-bold ${
                  r === c
                    ? "bg-emerald-100 text-emerald-900 border border-emerald-200"
                    : "bg-white text-slate-600 border border-slate-200"
                }`}
              >
                {val}
              </div>
            ))}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

export default function ModelsPage() {
  const [models, setModels] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    const [modelsRes, metricsRes, compRes] = await Promise.all([
      fetchModels(),
      fetchModelMetrics(),
      fetchModelComparison(),
    ]);
    if (modelsRes.success) setModels(modelsRes.data?.models ?? []);
    if (metricsRes.success) setMetrics(metricsRes.data);
    if (compRes.success) setComparison(compRes.data);
    if (!modelsRes.success && !metricsRes.success && !compRes.success) {
      setError(modelsRes.error || metricsRes.error || compRes.error);
    }
    setLoading(false);
  };

  useEffect(() => {
    load();
  }, []);

  const rfMetrics = metrics?.rf;
  const cnnMetrics = metrics?.cnn;

  return (
    <div className="flex flex-row min-h-screen bg-slate-50">
      <div className="sidebarFrame">
        <Sidebar />
      </div>

      <div className="mainFrame bg-slate-50 flex flex-col p-6 sm:p-8 gap-6 overflow-y-auto">
        {/* Header */}
        <header className="flex flex-wrap items-end justify-between gap-3 pb-3 border-b border-slate-200">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.15em] text-emerald-700">
              Model Zoo & Pipeline
            </p>
            <h1 className="mt-1 text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
              Deep Learning Models & Evaluation
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-slate-500">
              Random Forest, 3D-CNN, Vision Transformer (ViT), and CNN-Transformer Hybrid benchmark
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <button
              onClick={load}
              disabled={loading}
              className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 shadow-xs hover:bg-slate-50 transition"
            >
              <RefreshCw size={13} className={loading ? "animate-spin text-emerald-700" : ""} />
              Refresh
            </button>
          </div>
        </header>

        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-xs text-red-800 flex items-center gap-2">
            <AlertTriangle size={15} className="shrink-0 text-red-600" />
            <span>Backend communication notice: {error}</span>
          </div>
        )}

        {/* Model Comparison Grid (All 4 Architectures) */}
        {comparison?.models && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex items-center gap-2 mb-3">
              <BarChart2 className="text-emerald-700" size={17} />
              <h2 className="text-sm font-bold text-slate-900">
                Four-Architecture Benchmark (Spatial Test Split)
              </h2>
            </div>
            <p className="text-xs text-slate-500 mb-4">
              All models evaluated under spatial holdout conditions with isolation buffer.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
              {Object.entries(comparison.models).map(([name, m]) => (
                <div key={name} className="border border-slate-200 bg-slate-50/70 rounded-lg p-4 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <span className="font-bold text-slate-900 text-sm">{name}</span>
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded font-semibold ${
                          m.status === "evaluated"
                            ? "bg-emerald-100 text-emerald-800"
                            : "bg-amber-100 text-amber-800"
                        }`}
                      >
                        {(m.status ?? "ready").toUpperCase()}
                      </span>
                    </div>

                    {m.status === "evaluated" ? (
                      <div className="space-y-1.5 text-xs mt-3">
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
                      <p className="text-xs text-slate-500 italic mt-3">
                        {m.error || "Awaiting evaluation"}
                      </p>
                    )}
                  </div>

                  {m.inference_time_s != null && (
                    <div className="mt-4 pt-2 border-t border-slate-200 text-[11px] text-slate-400 flex justify-between">
                      <span>Latency:</span>
                      <span className="font-mono text-slate-600">{m.inference_time_s}s</span>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Model Architecture Descriptions */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-3">
            <Cpu className="text-emerald-700" size={17} />
            <h2 className="text-sm font-bold text-slate-900">Available Pipeline Models</h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                id: "rf",
                name: "Random Forest Baseline",
                type: "Ensemble Trees",
                desc: "Pixel-level spectrum classifier based on 100 decision trees.",
                tag: "Fast / Baseline"
              },
              {
                id: "cnn3d",
                name: "PyTorch 3D-CNN",
                type: "Spatial-Spectral CNN",
                desc: "Joint 3D convolution extracting spatial textures and contiguous spectral absorption bands.",
                tag: "Spatial-Spectral"
              },
              {
                id: "vit",
                name: "Vision Transformer",
                type: "Self-Attention ViT",
                desc: "Projects patch tokens to continuous embedding with multi-head self-attention.",
                tag: "Attention"
              },
              {
                id: "hybrid",
                name: "CNN-Transformer",
                type: "Hybrid Architecture",
                desc: "3D convolution frontend tokenizes spatial patches for a Transformer encoder backend.",
                tag: "Hybrid Deep Learning"
              }
            ].map((m) => (
              <div key={m.id} className="border border-slate-200 rounded-lg p-4 bg-slate-50/60">
                <span className="text-[10px] font-bold text-emerald-700 uppercase tracking-wider block mb-1">
                  {m.tag}
                </span>
                <h3 className="font-bold text-slate-900 text-sm">{m.name}</h3>
                <p className="text-[11px] font-medium text-slate-500 mb-2">{m.type}</p>
                <p className="text-xs text-slate-600 leading-relaxed">{m.desc}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Detailed Metrics */}
        {rfMetrics && rfMetrics.status === "evaluated" && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex items-center gap-2 mb-3">
              <ShieldCheck className="text-emerald-700" size={17} />
              <h2 className="text-sm font-bold text-slate-900">Random Forest Baseline Performance</h2>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <MetricBox label="Accuracy" value={`${(rfMetrics.metrics?.accuracy * 100).toFixed(1)}%`} colorClass="text-emerald-700" />
              <MetricBox label="Precision" value={`${(rfMetrics.metrics?.precision * 100).toFixed(1)}%`} />
              <MetricBox label="Recall" value={`${(rfMetrics.metrics?.recall * 100).toFixed(1)}%`} />
              <MetricBox label="F1-Score" value={`${(rfMetrics.metrics?.f1_score * 100).toFixed(1)}%`} colorClass="text-slate-900" />
            </div>

            {rfMetrics.confusion_matrix && (
              <ConfusionMatrixView
                matrix={rfMetrics.confusion_matrix.matrix}
                labels={rfMetrics.confusion_matrix.labels ?? ["Healthy (0)", "Stress (1)"]}
              />
            )}
          </section>
        )}
      </div>
    </div>
  );
}
