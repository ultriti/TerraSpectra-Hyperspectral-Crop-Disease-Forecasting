import { useEffect, useState } from "react";
import {
  Activity,
  CalendarClock,
  Grid,
  LoaderCircle,
  Pause,
  Play,
} from "lucide-react";

import { fetchSpectralTimeline, runTiledPrediction } from "../../services/api";

const ALERT_BADGES = {
  OPTIMAL: "border-emerald-200 bg-emerald-50 text-emerald-800",
  WATCH: "border-sky-200 bg-sky-50 text-sky-800",
  WARNING: "border-amber-200 bg-amber-50 text-amber-800",
  HIGH: "border-orange-200 bg-orange-50 text-orange-800",
  CRITICAL: "border-rose-200 bg-rose-50 text-rose-800",
};

export default function SpectralTimelineSlider({ onTimelineGeoJsonChange }) {
  const [timeline, setTimeline] = useState([]);
  const [activeIndex, setActiveIndex] = useState(4); // Default: Current (Week 0)
  const [isPlaying, setIsPlaying] = useState(false);

  // Tiled inference state
  const [tilingLoading, setTilingLoading] = useState(false);
  const [tilingResult, setTilingResult] = useState(null);

  useEffect(() => {
    let active = true;
    fetchSpectralTimeline().then((res) => {
      if (!active || !res.success) return;
      const stages = res.data?.timeline || [];
      setTimeline(stages);
      if (stages.length > 0) {
        const defaultIdx = Math.min(4, stages.length - 1);
        setActiveIndex(defaultIdx);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!isPlaying || timeline.length === 0) return;
    const timer = setInterval(() => {
      setActiveIndex((prev) => {
        const next = (prev + 1) % timeline.length;
        if (timeline[next]?.geojson && onTimelineGeoJsonChange) {
          onTimelineGeoJsonChange(timeline[next].geojson);
        }
        return next;
      });
    }, 1600);
    return () => clearInterval(timer);
  }, [isPlaying, timeline, onTimelineGeoJsonChange]);

  const handleSelectStage = (idx) => {
    setActiveIndex(idx);
    if (timeline[idx]?.geojson && onTimelineGeoJsonChange) {
      onTimelineGeoJsonChange(timeline[idx].geojson);
    }
  };

  const handleRunTiled = async () => {
    setTilingLoading(true);
    const res = await runTiledPrediction(32, 4);
    setTilingLoading(false);
    if (res.success) {
      setTilingResult(res.data);
    }
  };

  if (timeline.length === 0) return null;

  const current = timeline[activeIndex] || timeline[0];

  return (
    <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-50 text-emerald-700 border border-emerald-200">
            <CalendarClock size={16} />
          </div>
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Historical Spectral Health Timeline &amp; Pre-Symptomatic Forecast
            </h2>
            <p className="text-xs text-slate-500">
              Scrub across weeks to observe chlorophyll reflectance shifts on the map before visible leaf yellowing.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
          >
            {isPlaying ? <Pause size={13} /> : <Play size={13} />}
            {isPlaying ? "Pause" : "Play Progression"}
          </button>

          <button
            type="button"
            onClick={handleRunTiled}
            disabled={tilingLoading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-800 disabled:opacity-60"
          >
            {tilingLoading ? (
              <LoaderCircle size={13} className="animate-spin" />
            ) : (
              <Grid size={13} />
            )}
            Run Tiled HSI Stitch
          </button>
        </div>
      </div>

      {/* Timeline Range Slider */}
      <div className="space-y-2 px-1">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold text-slate-900">{current.date_label}</span>
          <span
            className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
              ALERT_BADGES[current.alert_level] || ALERT_BADGES.OPTIMAL
            }`}
          >
            {current.alert_level}
          </span>
        </div>

        <input
          type="range"
          min={0}
          max={timeline.length - 1}
          step={1}
          value={activeIndex}
          onChange={(e) => {
            setIsPlaying(false);
            handleSelectStage(Number(e.target.value));
          }}
          className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-700"
          aria-label="Spectral Health Timeline Slider"
        />

        <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-6">
          {timeline.map((stage, idx) => (
            <button
              key={stage.date_label}
              type="button"
              onClick={() => {
                setIsPlaying(false);
                handleSelectStage(idx);
              }}
              className={`rounded-md px-2 py-1 text-[11px] font-medium transition text-center truncate ${
                idx === activeIndex
                  ? "bg-emerald-50 text-emerald-800 font-bold border border-emerald-200"
                  : "text-slate-500 hover:bg-slate-50 hover:text-slate-800"
              }`}
            >
              {stage.week_offset === 0
                ? "Current"
                : stage.week_offset > 0
                ? `+${stage.week_offset}w Forecast`
                : `Week ${stage.week_offset}`}
            </button>
          ))}
        </div>
      </div>

      {/* Stage Metrics */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <StatBox label="Mean NDVI" value={current.ndvi_mean.toFixed(2)} />
        <StatBox label="Chlorophyll Index" value={current.chlorophyll_index.toFixed(2)} />
        <StatBox label="Red-Edge Shift" value={`+${current.red_edge_shift_nm} nm`} />
        <StatBox label="Stressed Area" value={`${current.stressed_acres} ac`} accent="text-rose-700" />
        <StatBox label="Healthy Canopy" value={`${current.healthy_pct}%`} accent="text-emerald-700" />
      </div>

      <div className="flex items-center gap-2 rounded-lg border border-slate-100 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
        <Activity size={14} className="shrink-0 text-emerald-700" />
        <span>
          <strong>Chemical Anomaly:</strong> {current.chemical_anomaly}
        </span>
      </div>

      {/* Tiled Inference Summary */}
      {tilingResult && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50/60 p-3.5 text-xs text-slate-800">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-bold text-emerald-900">
              Tiled Hyperspectral Inference Complete ({tilingResult.tiles_processed} overlapping {tilingResult.tile_size}×{tilingResult.tile_size} tiles stitched)
            </span>
            <span className="font-mono text-[11px] text-emerald-800">
              Cube: {tilingResult.cube_shape.join("×")} · Overlap: {tilingResult.overlap}px
            </span>
          </div>
          <p className="mt-1 text-slate-600">
            Healthy: <strong>{tilingResult.healthy_percent}%</strong> · Stressed:{" "}
            <strong>{tilingResult.stressed_percent}%</strong> ({tilingResult.stressed_acres} ac at 1,000-ac scale) · Mean Confidence:{" "}
            <strong>{(tilingResult.mean_confidence * 100).toFixed(1)}%</strong>
          </p>
        </div>
      )}
    </section>
  );
}

function StatBox({ label, value, accent = "text-slate-900" }) {
  return (
    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
      <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">{label}</p>
      <p className={`mt-1 text-base font-bold font-mono ${accent}`}>{value}</p>
    </div>
  );
}
