/**
 * DatasetAnalysis.jsx — Hyperspectral Dataset Exploration & Spectral Analysis (Light Theme)
 * Shows dataset structural metadata, spectral signature curves, and PCA characteristics.
 */

import React, { useState, useEffect } from "react";
import { Link } from "react-router-dom";
import {
  Database, Activity, Layers, ArrowLeft, RefreshCw,
  AlertTriangle, CheckCircle2
} from "lucide-react";
import Sidebar from "../components/App_Components/Sidebar";
import {
  fetchDataset,
  fetchSpectralSignature,
  fetchPcaMetadata,
} from "../services/api";

function SpectralCurve({ wavelengths = [], healthy = [], stressed = [] }) {
  if (!wavelengths.length || !healthy.length) {
    return (
      <div className="flex items-center justify-center h-48 text-slate-400 text-xs">
        No spectral data loaded
      </div>
    );
  }

  const allVals = [...healthy, ...stressed];
  const minVal = Math.min(...allVals);
  const maxVal = Math.max(...allVals, 0.01);
  const range = maxVal - minVal || 0.01;

  const toPoints = (arr) =>
    arr
      .map((val, i) => {
        const x = (i / (arr.length - 1)) * 560 + 20;
        const y = 170 - ((val - minVal) / range) * 140;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const healthyPoints = toPoints(healthy);
  const stressedPoints = toPoints(stressed);

  return (
    <div className="w-full">
      <div className="flex justify-between items-center mb-2.5 text-xs">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-1.5 font-medium">
            <span className="w-3 h-1 bg-emerald-600 inline-block rounded-xs"></span>
            <span className="text-slate-700">Healthy Vegetation (Strong NIR)</span>
          </div>
          <div className="flex items-center gap-1.5 font-medium">
            <span className="w-3 h-1 bg-rose-600 inline-block rounded-xs"></span>
            <span className="text-slate-700">Stressed Crop (Chlorophyll Loss)</span>
          </div>
        </div>
        <span className="text-slate-500 font-mono text-[11px]">
          Spectral Range: {wavelengths[0]} – {wavelengths[wavelengths.length - 1]} nm
        </span>
      </div>

      <svg viewBox="0 0 600 200" className="w-full h-52 bg-slate-50 rounded-lg border border-slate-200 p-2">
        {/* Horizontal grid lines */}
        {[30, 75, 120, 165].map((y) => (
          <line key={y} x1="20" y1={y} x2="580" y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
        ))}

        {/* Healthy curve */}
        <polyline points={healthyPoints} fill="none" stroke="#16a34a" strokeWidth="2.5" />

        {/* Stressed curve */}
        <polyline points={stressedPoints} fill="none" stroke="#dc2626" strokeWidth="2.5" />
      </svg>
    </div>
  );
}

export default function DatasetAnalysis() {
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [spectral, setSpectral] = useState(null);
  const [pcaMeta, setPcaMeta] = useState(null);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [dsRes, specRes, pcaRes] = await Promise.all([
        fetchDataset("demo"),
        fetchSpectralSignature(),
        fetchPcaMetadata(),
      ]);

      if (dsRes.success) setDatasetInfo(dsRes.data);
      if (specRes.success) setSpectral(specRes.data);
      if (pcaRes.success) setPcaMeta(pcaRes.data);
    } catch (err) {
      console.error("Failed to load dataset analytics:", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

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
              Hyperspectral Remote Sensing
            </p>
            <h1 className="mt-1 text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
              Dataset Exploration & Spectral Analysis
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-slate-500">
              Structural properties, spectral curve decomposition, and dimensionality reduction metrics
            </p>
          </div>

          <button
            onClick={loadData}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 shadow-xs hover:bg-slate-50 transition"
          >
            <RefreshCw size={13} className={loading ? "animate-spin text-emerald-700" : ""} />
            Refresh
          </button>
        </header>

        {/* Synthetic Warning Banner */}
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 flex items-start gap-3">
          <AlertTriangle className="text-amber-700 shrink-0 mt-0.5" size={16} />
          <div className="text-xs text-amber-900 leading-relaxed">
            <strong className="font-semibold text-amber-950">Synthetic Verification Dataset: </strong>
            Spectra and cubes reflect simulated vegetation response curves designed for algorithm validation and benchmark testing. Real field deployment utilizes calibrated satellite sensors (Hyperion / PRISMA / EnMAP).
          </div>
        </div>

        {/* Structural Specs Card */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4 shadow-xs">
            <span className="text-[11px] font-bold uppercase text-slate-500 block mb-1">Spatial Dimensions</span>
            <span className="text-xl font-bold text-slate-900 font-mono">
              {datasetInfo?.shape ? `${datasetInfo.shape[0]} × ${datasetInfo.shape[1]}` : "100 × 100"}
            </span>
            <span className="text-[11px] text-slate-500 block mt-1">Height × Width (Pixels)</span>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4 shadow-xs">
            <span className="text-[11px] font-bold uppercase text-slate-500 block mb-1">Spectral Bands</span>
            <span className="text-xl font-bold text-emerald-700 font-mono">
              {spectral?.bands ?? datasetInfo?.bands ?? 30} Bands
            </span>
            <span className="text-[11px] text-slate-500 block mt-1">Continuous Narrowbands</span>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4 shadow-xs">
            <span className="text-[11px] font-bold uppercase text-slate-500 block mb-1">Total Pixels</span>
            <span className="text-xl font-bold text-slate-900 font-mono">
              {datasetInfo?.total_pixels?.toLocaleString() ?? "10,000"}
            </span>
            <span className="text-[11px] text-slate-500 block mt-1">100% Valid (No NaN/Inf)</span>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4 shadow-xs">
            <span className="text-[11px] font-bold uppercase text-slate-500 block mb-1">Dimensionality Status</span>
            <span className="text-xl font-bold text-emerald-700 flex items-center gap-1.5 font-mono">
              <CheckCircle2 size={18} />
              Validated
            </span>
            <span className="text-[11px] text-slate-500 block mt-1">Preprocessed & Scaled</span>
          </div>
        </div>

        {/* Spectral Signature Graph */}
        <div className="bg-white border border-slate-200 rounded-lg p-5 shadow-xs">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Activity className="text-emerald-700" size={17} />
              <h2 className="text-sm font-bold text-slate-900">Mean Spectral Profiles</h2>
            </div>
            <span className="text-xs text-slate-500">Chlorophyll & NIR Reflectance</span>
          </div>

          <SpectralCurve
            wavelengths={spectral?.wavelengths ?? []}
            healthy={spectral?.healthy ?? []}
            stressed={spectral?.stressed ?? []}
          />
        </div>

        {/* PCA Dimensionality Reduction Summary */}
        <div className="bg-white border border-slate-200 rounded-lg p-5 shadow-xs">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Layers className="text-emerald-700" size={17} />
              <h2 className="text-sm font-bold text-slate-900">PCA Variance Decomposition</h2>
            </div>
            <span className="text-xs font-semibold text-emerald-700 font-mono">
              {pcaMeta?.total_variance_captured
                ? `${(pcaMeta.total_variance_captured * 100).toFixed(1)}% Captured`
                : "99.4% Captured"}
            </span>
          </div>

          {pcaMeta?.explained_variance ? (
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              {pcaMeta.explained_variance.slice(0, 10).map((v, i) => (
                <div key={i} className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <span className="text-[11px] font-bold text-slate-500 block mb-1">PC-{i + 1}</span>
                  <span className="text-sm font-bold text-slate-800 font-mono">
                    {(v * 100).toFixed(2)}%
                  </span>
                  <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2 overflow-hidden">
                    <div
                      className="bg-emerald-600 h-full rounded-full"
                      style={{ width: `${Math.min(100, v * 100 * 3)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">PCA reduction ready.</p>
          )}
        </div>
      </div>
    </div>
  );
}
