import { useEffect, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Download,
  History,
  Layers,
  MapPin,
  Satellite,
  Sparkles,
  Square,
} from "lucide-react";

import FarmMap from "../Map/FarmMap";
import SpectralTimelineSlider from "./SpectralTimelineSlider";
import { API_BASE_URL, fetchCapturedRegions } from "../../services/api";

export default function MapRegionCapturePanel() {
  const [captureResult, setCaptureResult] = useState(null);
  const [recentCaptures, setRecentCaptures] = useState([]);
  const [timelineGeoJson, setTimelineGeoJson] = useState(null);

  const loadHistory = async () => {
    const res = await fetchCapturedRegions();
    if (res.success && Array.isArray(res.data?.captures)) {
      setRecentCaptures(res.data.captures);
    }
  };

  useEffect(() => {
    let active = true;
    fetchCapturedRegions().then((res) => {
      if (active && res.success && Array.isArray(res.data?.captures)) {
        setRecentCaptures(res.data.captures);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const handleRegionAnalyzed = (data) => {
    setCaptureResult(data);
    loadHistory();
  };

  const summary = captureResult?.summary;
  const savedImageSrc = captureResult
    ? captureResult.localPreviewUrl || `${API_BASE_URL}${captureResult.image_url}`
    : null;

  return (
    <section className="space-y-5">
      {/* Header Banner */}
      <header className="rounded-xl border border-emerald-100 bg-gradient-to-r from-emerald-50 to-white p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="rounded-lg bg-emerald-700 p-2.5 text-white shadow-xs">
              <Satellite size={20} />
            </div>
            <div>
              <p className="text-xs font-bold uppercase tracking-[0.14em] text-emerald-800">
                RGB map preview · Interactive Region Capture
              </p>
              <h1 className="mt-1 text-xl font-extrabold text-slate-900 sm:text-2xl">
                Capture a map area for an RGB index preview
              </h1>
              <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-600">
                Click the <span className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-1.5 py-0.5 text-xs font-semibold text-slate-800"><Square size={11} /> Select Area</span> button on the map, drag a rectangle over a field, and click <strong>Save &amp; Send to Backend</strong> to calculate visible-RGB ExG/GLI/VARI indices.
              </p>
              <p className="mt-2 max-w-3xl rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-5 text-amber-900">
                This preview analyzes RGB basemap pixels with fixed heuristics. It is not
                a trained model, Sentinel-2 multispectral inference, or an agronomic
                water-stress diagnosis. Use the Sentinel-2 GeoTIFF tab for checkpoint-based
                inference.
              </p>
            </div>
          </div>
        </div>
      </header>

      {/* Interactive Map */}
      <FarmMap
        onRegionAnalyzed={handleRegionAnalyzed}
        externalPredictions={timelineGeoJson}
      />

      {/* Historical Spectral Health Timeline Slider & Tiled HSI Inference */}
      <SpectralTimelineSlider onTimelineGeoJsonChange={setTimelineGeoJson} />

      {/* Captured Image & Analysis Results */}
      {captureResult && summary && (
        <div className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div>
              <div className="flex items-center gap-2">
                <CheckCircle2 size={18} className="text-emerald-700" />
                <h2 className="text-base font-bold text-slate-900">
                  {captureResult.area_name} — Saved &amp; Analyzed
                </h2>
                <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800">
                  {captureResult.source === "mapbox_static_api"
                    ? "Mapbox Static API"
                    : "Mapbox GL Canvas"}
                </span>
              </div>
              <p className="mt-1 text-xs font-mono text-slate-500">
                ID: {captureResult.capture_id} · {captureResult.area_acres} acres ({captureResult.area_hectares} ha) · {captureResult.image_dimensions?.width}×{captureResult.image_dimensions?.height}px
              </p>
            </div>

            <a
              href={`${API_BASE_URL}${captureResult.image_url}`}
              download={`${captureResult.capture_id}.png`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 hover:text-slate-900"
            >
              <Download size={14} />
              Download Saved Image
            </a>
          </div>

          {/* Side-by-Side Image & Stress Heatmap */}
          <div className="grid gap-4 md:grid-cols-2">
            <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
              <div className="flex items-center justify-between border-b border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700">
                <span className="flex items-center gap-1.5">
                  <Camera size={14} className="text-emerald-700" />
                  Saved Satellite Capture
                </span>
                <span className="text-[11px] font-normal text-slate-500">Stored on backend</span>
              </div>
              <div className="relative flex h-64 items-center justify-center bg-slate-100 p-2">
                {savedImageSrc && (
                  <img
                    src={savedImageSrc}
                    alt={captureResult.area_name}
                    className="max-h-full max-w-full rounded object-contain shadow-xs"
                  />
                )}
              </div>
            </div>

            <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
              <div className="flex items-center justify-between border-b border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700">
                <span className="flex items-center gap-1.5">
                  <Layers size={14} className="text-emerald-700" />
                  Vegetation Stress Heatmap
                </span>
                <span className="text-[11px] font-normal text-slate-500">ExG / GLI / VARI</span>
              </div>
              <div className="relative flex h-64 items-center justify-center bg-slate-900/5 p-2">
                {savedImageSrc && (
                  <div className="relative flex h-full w-full items-center justify-center">
                    <img
                      src={savedImageSrc}
                      alt="Base satellite"
                      className="max-h-full max-w-full rounded object-contain"
                    />
                    {captureResult.heatmap_data_url && (
                      <img
                        src={captureResult.heatmap_data_url}
                        alt="Stress heatmap overlay"
                        className="absolute inset-0 m-auto max-h-full max-w-full rounded object-contain"
                      />
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Summary KPIs */}
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <MetricTile
              label="Healthy Canopy"
              value={`${summary.healthy_percent}%`}
              accent="text-emerald-700"
            />
            <MetricTile
              label="Moderate Stress"
              value={`${summary.moderate_percent}%`}
              accent="text-amber-600"
            />
            <MetricTile
              label="Stressed / Dry"
              value={`${summary.stressed_percent}%`}
              accent="text-rose-600"
            />
            <MetricTile
              label="Stress Score"
              value={`${summary.stress_score} / 100`}
              accent="text-slate-900"
            />
            <MetricTile
              label="Mean ExG Index"
              value={summary.exg_mean.toFixed(3)}
              accent="text-slate-900"
            />
          </div>

          {/* Recommendation Box */}
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-700">
                <Sparkles size={14} className="text-emerald-700" />
                Agronomic Assessment ({summary.severity})
              </span>
              <span className="text-[11px] font-mono text-slate-500">
                GLI: {summary.gli_mean} · VARI: {summary.vari_mean}
              </span>
            </div>
            <p className="mt-1.5 text-sm leading-6 text-slate-700">
              {summary.recommendation}
            </p>
          </div>
        </div>
      )}

      {/* Saved Region Captures History */}
      {recentCaptures.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
            <History size={16} className="text-emerald-700" />
            <h2 className="text-sm font-bold text-slate-900">
              Saved Region Captures ({recentCaptures.length})
            </h2>
          </div>
          <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {recentCaptures.slice(0, 6).map((item) => (
              <div
                key={item.capture_id}
                className="flex items-center gap-3 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5"
              >
                <img
                  src={`${API_BASE_URL}${item.image_url}`}
                  alt={item.area_name}
                  className="h-14 w-14 shrink-0 rounded border border-slate-200 object-cover bg-slate-200"
                />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs font-bold text-slate-900">
                    {item.area_name}
                  </p>
                  <p className="mt-0.5 flex items-center gap-1 text-[11px] text-slate-500">
                    <MapPin size={10} />
                    {item.area_acres} ac · Stress {item.summary?.stress_score ?? 0}%
                  </p>
                  <a
                    href={`${API_BASE_URL}${item.image_url}`}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-1 inline-block text-[11px] font-semibold text-emerald-700 hover:underline"
                  >
                    View Saved PNG
                  </a>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

function MetricTile({ label, value, accent = "text-slate-900" }) {
  return (
    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3.5">
      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
        {label}
      </p>
      <p className={`mt-1 text-lg font-bold ${accent}`}>{value}</p>
    </div>
  );
}
