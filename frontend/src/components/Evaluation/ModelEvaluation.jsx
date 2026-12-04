import { useCallback, useEffect, useState } from "react";
import Sidebar from "../App_Components/Sidebar";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const METRICS = [
  { key: "accuracy", label: "Accuracy", hint: "Correct classifications" },
  { key: "precision", label: "Precision", hint: "Correct stress calls" },
  { key: "recall", label: "Recall", hint: "Stress pixels found" },
  { key: "f1_score", label: "F1-score", hint: "Precision / recall balance" },
];

const MODEL_STYLE = {
  "Random Forest": {
    bar: "bg-amber-600",
    dot: "bg-amber-600",
    text: "text-amber-800",
  },
  "3D-CNN": {
    bar: "bg-emerald-600",
    dot: "bg-emerald-600",
    text: "text-emerald-800",
  },
};
const styleOf = (name) =>
  MODEL_STYLE[name] || {
    bar: "bg-sky-600",
    dot: "bg-sky-600",
    text: "text-sky-800",
  };

const pct = (v) => `${(Number(v) * 100).toFixed(2)}%`;
const clamp = (v) => Math.max(0, Math.min(100, Number(v) * 100));
const cell = (v) => (typeof v === "number" ? Number(v.toFixed(4)) : v);

function Section({ title, subtitle, children }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white shadow-xs overflow-hidden">
      <header className="border-b border-slate-100 bg-slate-50/60 px-6 py-4">
        <h2 className="text-base font-bold text-slate-900">{title}</h2>
        {subtitle && (
          <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>
        )}
      </header>
      <div className="p-6">{children}</div>
    </section>
  );
}

function InfoTile({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
      <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
        {label}
      </p>
      <p className="mt-1.5 truncate text-lg font-bold text-slate-900">
        {value}
      </p>
    </div>
  );
}

function MetricCard({ model, label, hint, value }) {
  const s = styleOf(model);
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-5">
      <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-600">
        <span className={`h-2.5 w-2.5 rounded-full ${s.dot}`} />
        {model} · {label}
      </div>
      <p className={`mt-3 text-3xl font-extrabold ${s.text}`}>{pct(value)}</p>
      <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-200">
        <div
          className={`h-full rounded-full ${s.bar}`}
          style={{ width: `${clamp(value)}%` }}
        />
      </div>
      <p className="mt-2 text-xs text-slate-500">{hint}</p>
    </div>
  );
}

export default function ModelEvaluation() {
  const [evaluation, setEvaluation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_URL}/api/evaluation`);
      if (!res.ok) {
        throw new Error(`Evaluation data request failed (HTTP ${res.status})`);
      }
      const data = await res.json();
      setEvaluation(data);
    } catch (err) {
      setError(err?.message || "Failed to load evaluation metrics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) {
    return (
      <div className="flex flex-row min-h-screen bg-slate-50">
        <div className="sidebarFrame">
          <Sidebar />
        </div>
        <div className="mainFrame bg-slate-50 flex flex-col p-6 sm:p-8 animate-pulse gap-6">
          <div className="h-20 rounded-xl bg-slate-200/70" />
          <div className="grid gap-4 sm:grid-cols-3">
            {[0, 1, 2].map((i) => (
              <div key={i} className="h-20 rounded-xl bg-slate-200/70" />
            ))}
          </div>
          <div className="h-64 rounded-xl bg-slate-200/70" />
        </div>
      </div>
    );
  }

  if (error || !evaluation) {
    return (
      <div className="flex flex-row min-h-screen bg-slate-50">
        <div className="sidebarFrame">
          <Sidebar />
        </div>
        <div className="mainFrame bg-slate-50 flex flex-col p-6 sm:p-8">
          <div className="rounded-xl border border-red-200 bg-red-50 p-8 text-center max-w-xl mx-auto my-12">
            <h2 className="text-lg font-bold text-red-900">
              Evaluation data unavailable
            </h2>
            <p className="mt-2 text-sm text-red-700">{error}</p>
            <p className="mt-1 text-xs text-slate-500">
              Verify that the FastAPI server is running at {API_URL}.
            </p>
            <button
              onClick={load}
              className="mt-4 rounded-lg bg-red-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-red-700"
            >
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  const models = evaluation.models || [];
  const reliability = evaluation.reliability || [];

  const best = Object.fromEntries(
    METRICS.map(({ key }) => [
      key,
      Math.max(...models.map((m) => Number(m[key]))),
    ]),
  );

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
              TerraSpectra / Phase 04
            </p>
            <h1 className="mt-1 text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
              Model Evaluation & Reliability
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-slate-500">
              Standardized spatial holdout performance on hyperspectral benchmark dataset
            </p>
          </div>
          <button
            onClick={load}
            className="rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 shadow-xs hover:bg-slate-50 transition"
          >
            Refresh Metrics
          </button>
        </header>

        {/* Dataset metadata */}
        <div className="grid gap-4 sm:grid-cols-3">
          <InfoTile label="Dataset" value={evaluation.dataset} />
          <InfoTile
            label="Holdout Test Pixels"
            value={evaluation.test_samples?.toLocaleString() ?? "—"}
          />
          <InfoTile
            label="Models Benchmarked"
            value={`${models.length} Architectures`}
          />
        </div>

        {/* Metric cards */}
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {models.flatMap((m) =>
            METRICS.map(({ key, label, hint }) => (
              <MetricCard
                key={`${m.name}-${key}`}
                model={m.name}
                label={label}
                hint={hint}
                value={m[key]}
              />
            )),
          )}
        </div>

        {/* Side-by-side comparison */}
        <Section
          title="Direct Model Performance Comparison"
          subtitle="Model metrics with top performance highlighted"
        >
          <div className="space-y-6">
            {METRICS.map(({ key, label, hint }) => (
              <div key={key} className="space-y-2">
                <div className="flex items-baseline justify-between">
                  <div>
                    <span className="text-sm font-bold text-slate-800">
                      {label}
                    </span>
                    <span className="ml-2 text-xs text-slate-500">
                      {hint}
                    </span>
                  </div>
                </div>

                <div className="space-y-2">
                  {models.map((m) => {
                    const isWinner = Number(m[key]) === best[key];
                    const s = styleOf(m.name);
                    return (
                      <div
                        key={m.name}
                        className="grid grid-cols-[140px_1fr_70px] items-center gap-3 text-xs"
                      >
                        <span className="truncate font-semibold text-slate-700 flex items-center gap-1.5">
                          <span className={`h-2 w-2 rounded-full ${s.dot}`} />
                          {m.name}
                        </span>
                        <div className="h-3 overflow-hidden rounded-full bg-slate-100 border border-slate-200">
                          <div
                            className={`h-full rounded-full ${s.bar}`}
                            style={{ width: `${clamp(m[key])}%` }}
                          />
                        </div>
                        <span
                          className={`text-right font-mono font-bold ${
                            isWinner ? "text-emerald-700" : "text-slate-600"
                          }`}
                        >
                          {pct(m[key])}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </Section>

        {/* Tabular details */}
        <Section
          title="Detailed Metrics Breakdown"
          subtitle="Precision, Recall, Accuracy, and F1-score"
        >
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-3">Model</th>
                  {METRICS.map(({ key, label }) => (
                    <th key={key} className="px-4 py-3 text-right">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {models.map((m) => (
                  <tr key={m.name} className="hover:bg-slate-50/60 transition">
                    <td className="px-4 py-3 font-semibold text-slate-800">
                      {m.name}
                    </td>
                    {METRICS.map(({ key }) => (
                      <td
                        key={key}
                        className="px-4 py-3 text-right font-mono font-semibold text-slate-700"
                      >
                        {pct(m[key])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>

        {/* Confusion matrices */}
        <Section
          title="Confusion Matrices"
          subtitle="Actual versus predicted classifications across test sectors"
        >
          <div className="flex justify-center rounded-lg border border-slate-200 bg-white p-4">
            <img
              src={`${API_URL}${evaluation.confusion_matrix_url}`}
              alt="Confusion matrices for the evaluated models"
              className="max-h-[440px] w-auto max-w-full object-contain"
            />
          </div>
        </Section>

        {/* Reliability */}
        <Section
          title="Prediction Reliability Metrics"
          subtitle="Probability distribution quality and class calibration"
        >
          {reliability.length > 0 ? (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-sm">
                <thead className="bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-600 border-b border-slate-200">
                  <tr>
                    {Object.keys(reliability[0]).map((k) => (
                      <th key={k} className="px-4 py-3">
                        {k.replaceAll("_", " ")}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {reliability.map((row, i) => (
                    <tr key={i} className="hover:bg-slate-50/60 transition">
                      {Object.values(row).map((v, j) => (
                        <td
                          key={j}
                          className="px-4 py-3 tabular-nums text-slate-700 font-mono text-xs"
                        >
                          {cell(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              Reliability metrics have not been computed yet.
            </div>
          )}
        </Section>

        {/* Disclaimer */}
        <footer className="rounded-xl border border-amber-200 bg-amber-50 p-4">
          <p className="text-xs font-bold text-amber-900">
            ⚠️ Verification Notice
          </p>
          <p className="mt-1 text-xs leading-relaxed text-amber-800">
            These metrics are derived from spatial test splits on benchmark hyperspectral arrays. Field accuracy depends on flight sensor calibration and localized ground truthing.
          </p>
        </footer>
      </div>
    </div>
  );
}
