import { useState } from "react";
import { Map, Upload } from "lucide-react";
import MapRegionCapturePanel from "../components/Analytics/MapRegionCapturePanel";
import FarmStressAnalysis from "../components/Analytics/FarmStressAnalysis";

export default function Dashboard() {
  const [activeMode, setActiveMode] = useState("scene-upload");

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 p-5 sm:p-8">
      {/* Mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-xs">
          <button
            type="button"
            onClick={() => setActiveMode("map-capture")}
            className={`inline-flex items-center gap-2 rounded-md px-3.5 py-2 text-xs font-semibold transition ${
              activeMode === "map-capture"
                ? "bg-emerald-700 text-white shadow-xs"
                : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
            }`}
          >
            <Map size={14} />
            RGB Map Capture Preview
          </button>
          <button
            type="button"
            onClick={() => setActiveMode("scene-upload")}
            className={`inline-flex items-center gap-2 rounded-md px-3.5 py-2 text-xs font-semibold transition ${
              activeMode === "scene-upload"
                ? "bg-emerald-700 text-white shadow-xs"
                : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
            }`}
          >
            <Upload size={14} />
            Sentinel-2 GeoTIFF Inference
          </button>
        </div>
      </div>

      {activeMode === "map-capture" ? (
        <MapRegionCapturePanel />
      ) : (
        <FarmStressAnalysis />
      )}
    </main>
  );
}
