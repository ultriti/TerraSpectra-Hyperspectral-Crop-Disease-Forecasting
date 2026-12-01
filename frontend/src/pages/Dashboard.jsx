import { useState } from "react";

import FarmInformationPanel from "../components/Analytics/FarmInformationPanel";
import FarmMap from "../components/Map/FarmMap";
import { farmBoundary } from "../data/farmData";

import PredictionVisualization from "../components/App_Components/PredictionVisualization";
import DiseaseConfidenceHeatmap from "../components/Analytics/DiseaseConfidenceHeatmap";
import FarmMonitoringAnalytics from "../components/Analytics/FarmMonitoringAnalytics";

const TABS = [
  {
    id: "prediction",
    icon: "🧠",
    label: "Prediction",
    hint: "Stress classification map",
    Component: PredictionVisualization,
  },
  {
    id: "heatmap",
    icon: "🔥",
    label: "Confidence Heatmap",
    hint: "Pixel-level probability",
    Component: DiseaseConfidenceHeatmap,
  },
  {
    id: "analytics",
    icon: "📊",
    label: "Monitoring Analytics",
    hint: "Trends and field metrics",
    Component: FarmMonitoringAnalytics,
  },
];

function Card({ title, subtitle, children }) {
  return (
    <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
      <header className="border-b border-slate-100 bg-slate-50/60 px-6 py-4">
        <h3 className="text-base font-bold text-slate-900">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
      </header>
      {children}
    </section>
  );
}

function Dashboard() {
  const farm = farmBoundary.features[0];
  const [active, setActive] = useState(TABS[0].id);
  const { Component: ActiveComponent, label } = TABS.find((t) => t.id === active);

  const farmInfo = {
    name: farm.properties.name,
    cropType: farm.properties.crop,
    area: farm.properties.area,
    latitude: 13.2940,
    longitude: 77.5230,
    status: "Active – Hyperspectral Monitoring",
    lastUpdated: "28 Nov 2026",
  };

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-6 p-6 sm:p-8">
      {/* Page header */}
      <header className="flex flex-wrap items-end justify-between gap-3 pb-2 border-b border-slate-200/80">
        <div>
          <p className="text-xs font-bold uppercase tracking-[0.15em] text-emerald-700">
            Agricultural GIS Monitoring
          </p>
          <h1 className="mt-1 text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
            Farm Crop Health Dashboard
          </h1>
          <p className="mt-1 text-xs sm:text-sm text-slate-500">
            Continuous narrowband hyperspectral analysis and predictive stress identification
          </p>
        </div>
        <span className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 shadow-xs">
          Last Synced: {farmInfo.lastUpdated}
        </span>
      </header>

      {/* Farm Information Panel */}
      <FarmInformationPanel farm={farmInfo} />

      {/* Map View */}
      <Card
        title="Interactive Farm Geographic Boundary"
        subtitle="High-resolution satellite view overlaid with sector boundaries and classified prediction points"
      >
        <div className="h-[60vh] min-h-[360px] w-full">
          <FarmMap />
        </div>
      </Card>

      {/* Analytics tabs */}
      <div className="flex flex-col gap-4">
        <div
          role="tablist"
          aria-label="Analytics views"
          className="grid grid-cols-1 gap-2 rounded-xl border border-slate-200 bg-slate-100 p-1.5 sm:grid-cols-3"
        >
          {TABS.map(({ id, icon, label, hint }) => {
            const selected = active === id;
            return (
              <button
                key={id}
                role="tab"
                aria-selected={selected}
                onClick={() => setActive(id)}
                className={`flex items-center gap-3 rounded-lg px-4 py-3 text-left transition focus:outline-none ${
                  selected
                    ? "bg-white text-emerald-900 font-semibold shadow-xs border border-slate-200"
                    : "text-slate-600 hover:bg-white/70 hover:text-slate-900"
                }`}
              >
                <span className="text-lg" aria-hidden>
                  {icon}
                </span>
                <span className="min-w-0">
                  <span className="block truncate text-sm font-semibold">{label}</span>
                  <span
                    className={`block truncate text-xs ${
                      selected ? "text-emerald-700" : "text-slate-500"
                    }`}
                  >
                    {hint}
                  </span>
                </span>
              </button>
            );
          })}
        </div>

        <div role="tabpanel" aria-label={label}>
          <ActiveComponent />
        </div>
      </div>
    </div>
  );
}

export default Dashboard;
