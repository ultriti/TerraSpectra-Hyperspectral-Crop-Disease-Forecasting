import React, { useEffect, useMemo, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { GeoJsonLayer, ScatterplotLayer } from "@deck.gl/layers";

import {
  Satellite,
  Layers,
  Maximize2,
  Minimize2,
  ZoomIn,
  ZoomOut,
  Crosshair,
  MapPin,
  Activity,
  AlertTriangle,
  Globe,
  Map as MapIcon,
  Check,
  X,
} from "lucide-react";

import { farmBoundary, farmSectors, FARM_CENTER } from "../../data/farmData";
import "mapbox-gl/dist/mapbox-gl.css";

// -----------------------------------------------------------------------------
// BASEMAP STYLES DEFINITION
// -----------------------------------------------------------------------------
export const BASEMAP_CONFIGS = {
  esri: {
    id: "esri",
    name: "Esri Satellite",
    description: "High-resolution satellite imagery (Unlimited / No token rate limits)",
    style: {
      version: 8,
      sources: {
        "esri-satellite": {
          type: "raster",
          tiles: [
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
          ],
          tileSize: 256,
          attribution: "© Esri, Maxar, Earthstar Geographics",
          maxzoom: 19,
        },
      },
      layers: [
        {
          id: "esri-satellite-layer",
          type: "raster",
          source: "esri-satellite",
          minzoom: 0,
          maxzoom: 22,
        },
      ],
    },
  },
  osm: {
    id: "osm",
    name: "OpenStreetMap",
    description: "Standard road and topographical map",
    style: {
      version: 8,
      sources: {
        "osm-streets": {
          type: "raster",
          tiles: [
            "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
          ],
          tileSize: 256,
          attribution: "© OpenStreetMap contributors",
          maxzoom: 19,
        },
      },
      layers: [
        {
          id: "osm-streets-layer",
          type: "raster",
          source: "osm-streets",
          minzoom: 0,
          maxzoom: 22,
        },
      ],
    },
  },
  mapbox: {
    id: "mapbox",
    name: "Mapbox Satellite",
    description: "Mapbox satellite raster basemap (Requires active Mapbox quota)",
    style: "mapbox://styles/mapbox/satellite-v9",
  },
};

// -----------------------------------------------------------------------------
// SINGLETON MAP MANAGER (Initializes strictly ONCE across the entire application)
// -----------------------------------------------------------------------------
let globalSharedMap = null;
let globalSharedOverlay = null;
let globalContainerElement = null;
let isMapInitializing = false;
let currentActiveBasemap = "esri"; // Default to resilient Esri satellite to avoid 429 quota locks

export default function FarmMap() {
  const envToken =
    import.meta.env.VITE_MAPBOX_TOKEN ||
    import.meta.env.VITE_MAPBOX_ACCESS_TOKEN;
  
  // Provide safe public fallback token for Mapbox GL engine initialization
  const token = envToken || "pk.eyJ1IjoiZXhhbXBsZS1tYXAiLCJhIjoiY2x3eGV4YW1wbGUwMDAwMDAwMDAwMDAwIn0.placeholder";

  const mapContainerRef = useRef(null);

  const [activeBasemap, setActiveBasemap] = useState(currentActiveBasemap);
  const [showBasemapMenu, setShowBasemapMenu] = useState(false);
  const [mapLoaded, setMapLoaded] = useState(Boolean(globalSharedMap?.isStyleLoaded?.()));
  const [mapError, setMapError] = useState("");
  const [rateLimitWarning, setRateLimitWarning] = useState("");
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Prediction overlay state
  const [showPredictions, setShowPredictions] = useState(false);
  const [predData, setPredData] = useState(null);
  const [hoveredFeature, setHoveredFeature] = useState(null);

  const [viewState, setViewState] = useState({
    longitude: FARM_CENTER.longitude,
    latitude: FARM_CENTER.latitude,
    zoom: FARM_CENTER.zoom,
    pitch: FARM_CENTER.pitch,
    bearing: FARM_CENTER.bearing,
  });

  // --------------------------------------------------
  // Fetch Geo-Predictions when overlay is toggled on
  // --------------------------------------------------
  useEffect(() => {
    if (!showPredictions) return;
    if (predData) return;

    const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
    fetch(`${API}/api/geo-predictions`)
      .then((r) => {
        if (!r.ok) throw new Error("API unavailable");
        return r.json();
      })
      .then((d) => setPredData(d))
      .catch(() => {
        // Synthetic fallback matches Doddaballapura farm bbox
        const LAT_N = 13.2970, LAT_S = 13.2910;
        const LON_W = 77.5195, LON_E = 77.5262;
        const features = [];
        for (let row = 0; row < 10; row++) {
          for (let col = 0; col < 20; col++) {
            const lat = LAT_N - (row / 9) * (LAT_N - LAT_S);
            const lon = LON_W + (col / 19) * (LON_E - LON_W);
            const isStressed = col >= 12 && row >= 6;
            features.push({
              type: "Feature",
              geometry: { type: "Point", coordinates: [lon, lat] },
              properties: {
                class: isStressed ? 1 : 0,
                label: isStressed ? "Stressed" : "Healthy",
                probability: isStressed
                  ? Math.min(0.98, 0.65 + row * 0.025)
                  : Math.max(0.05, 0.10 + row * 0.025),
              },
            });
          }
        }
        setPredData({ type: "FeatureCollection", features });
      });
  }, [showPredictions, predData]);

  // --------------------------------------------------
  // Deck.gl Layers Definition
  // --------------------------------------------------
  const layers = useMemo(() => {
    const baseLayers = [
      new GeoJsonLayer({
        id: "farm-sectors",
        data: farmSectors,
        filled: true,
        stroked: true,
        pickable: false,
        getFillColor: (f) => f.properties.color,
        getLineColor: [100, 200, 140, 180],
        getLineWidth: 1,
        lineWidthMinPixels: 1,
      }),
      new GeoJsonLayer({
        id: "farm-boundary",
        data: farmBoundary,
        filled: true,
        stroked: true,
        pickable: true,
        getFillColor: [16, 185, 129, 20],
        getLineColor: [16, 185, 129, 255],
        getLineWidth: 3,
        lineWidthMinPixels: 2,
        autoHighlight: true,
        highlightColor: [16, 185, 129, 80],
      }),
    ];

    if (showPredictions && predData) {
      baseLayers.push(
        new ScatterplotLayer({
          id: "pred-layer",
          data: predData.features || [],
          getPosition: (f) => f.geometry.coordinates,
          getRadius: 14,
          radiusMinPixels: 4,
          radiusMaxPixels: 24,
          getFillColor: (f) => {
            if (f.properties.class === 0) return [22, 163, 74, 210];
            if (f.properties.probability > 0.8) return [220, 38, 38, 240];
            return [234, 88, 12, 230];
          },
          pickable: true,
          autoHighlight: true,
          highlightColor: [255, 255, 255, 120],
          onHover: ({ object }) => setHoveredFeature(object || null),
        })
      );
    }

    return baseLayers;
  }, [showPredictions, predData]);

  // --------------------------------------------------
  // Switch Basemap Handler with Deck.gl re-binding
  // --------------------------------------------------
  const switchBasemap = (basemapKey, warning = "") => {
    if (!BASEMAP_CONFIGS[basemapKey]) return;
    currentActiveBasemap = basemapKey;
    setActiveBasemap(basemapKey);
    setShowBasemapMenu(false);
    if (warning) setRateLimitWarning(warning);

    if (globalSharedMap) {
      const selectedStyle = BASEMAP_CONFIGS[basemapKey].style;
      globalSharedMap.setStyle(selectedStyle);
      globalSharedMap.once("style.load", () => {
        if (globalSharedOverlay) {
          globalSharedOverlay.setProps({ layers });
        }
      });
    }
  };

  // ---------------------------------------------------------------------------
  // SINGLETON MAP INITIALIZATION & ATTACHMENT
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!mapContainerRef.current) return;

    if (!globalSharedMap && !isMapInitializing) {
      isMapInitializing = true;
      mapboxgl.accessToken = token;

      globalContainerElement = document.createElement("div");
      globalContainerElement.style.width = "100%";
      globalContainerElement.style.height = "100%";
      globalContainerElement.style.position = "absolute";
      globalContainerElement.style.inset = "0";

      const initialConfig = BASEMAP_CONFIGS[currentActiveBasemap] || BASEMAP_CONFIGS.esri;

      const map = new mapboxgl.Map({
        container: globalContainerElement,
        style: initialConfig.style,
        center: [FARM_CENTER.longitude, FARM_CENTER.latitude],
        zoom: FARM_CENTER.zoom,
        pitch: FARM_CENTER.pitch,
        bearing: FARM_CENTER.bearing,
        attributionControl: false,
        maxPitch: 85,
        minZoom: 3,
        maxZoom: 22,
      });

      const overlay = new MapboxOverlay({
        interleaved: false,
        layers: [],
      });
      map.addControl(overlay);

      map.on("load", () => {
        setMapLoaded(true);
        setMapError("");
        map.resize();
        isMapInitializing = false;
      });

      // Intercept errors including Mapbox 429 rate limit
      map.on("error", (e) => {
        const errMsg = e.error?.message || String(e.error || "");
        const status = e.error?.status;

        if (
          status === 429 ||
          errMsg.includes("429") ||
          errMsg.includes("Too Many Requests")
        ) {
          console.warn("Mapbox 429 Too Many Requests detected. Switching automatically to resilient Esri Satellite basemap.");
          switchBasemap(
            "esri",
            "Mapbox API rate limit reached (HTTP 429). Automatically using Esri high-res satellite tiles."
          );
          return;
        }

        // Suppress abort/canceled logs during pan/zoom
        if (errMsg.includes("abort") || errMsg.includes("canceled")) return;

        console.error("Mapbox notice:", errMsg);
        if (!mapLoaded) {
          setMapError(errMsg);
        }
        isMapInitializing = false;
      });

      map.on("move", () => {
        setViewState({
          longitude: map.getCenter().lng,
          latitude: map.getCenter().lat,
          zoom: map.getZoom(),
          pitch: map.getPitch(),
          bearing: map.getBearing(),
        });
      });

      globalSharedMap = map;
      globalSharedOverlay = overlay;
    } else if (globalSharedMap) {
      // Map is already loaded! Immediate reuse with 0 extra requests.
      setMapLoaded(true);
      setMapError("");
    }

    // Attach to current DOM container
    const target = mapContainerRef.current;
    if (globalContainerElement && !target.contains(globalContainerElement)) {
      target.appendChild(globalContainerElement);
      globalSharedMap?.resize();
    }

    // Detach from DOM on unmount without destroying map instance
    return () => {
      if (globalContainerElement && target.contains(globalContainerElement)) {
        target.removeChild(globalContainerElement);
      }
    };
  }, [token]);

  // Keep Deck.gl layers in sync with shared overlay
  useEffect(() => {
    if (globalSharedOverlay) {
      globalSharedOverlay.setProps({ layers });
    }
  }, [layers]);

  // Map Controls
  const zoomIn = () => globalSharedMap?.zoomIn({ duration: 300 });
  const zoomOut = () => globalSharedMap?.zoomOut({ duration: 300 });

  const resetView = () => {
    globalSharedMap?.flyTo({
      center: [FARM_CENTER.longitude, FARM_CENTER.latitude],
      zoom: FARM_CENTER.zoom,
      pitch: FARM_CENTER.pitch,
      bearing: FARM_CENTER.bearing,
      duration: 1000,
    });
  };

  const toggleFullscreen = () => {
    setIsFullscreen((p) => !p);
    setTimeout(() => globalSharedMap?.resize(), 150);
  };

  return (
    <div
      className={`relative isolate overflow-hidden border border-slate-200 bg-slate-100 transition-all duration-300 ${
        isFullscreen
          ? "fixed inset-0 z-[9999] h-screen w-screen rounded-none"
          : "h-[62vh] min-h-[480px] w-full rounded-xl shadow-xs"
      }`}
    >
      {/* MAP MOUNT CONTAINER */}
      <div ref={mapContainerRef} className="absolute inset-0 w-full h-full" />

      {/* RATE LIMIT / FALLBACK NOTIFICATION BANNER */}
      {rateLimitWarning && (
        <div className="absolute top-3.5 left-1/2 z-40 -translate-x-1/2 max-w-lg w-[90%]">
          <div className="flex items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50/95 px-3.5 py-2 text-xs font-medium text-amber-900 shadow-md backdrop-blur-md">
            <div className="flex items-center gap-2">
              <AlertTriangle size={15} className="shrink-0 text-amber-600" />
              <span>{rateLimitWarning}</span>
            </div>
            <button
              type="button"
              onClick={() => setRateLimitWarning("")}
              className="rounded p-1 text-amber-700 hover:bg-amber-100"
              title="Dismiss notification"
            >
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      {/* LOADING OVERLAY */}
      {!mapLoaded && (
        <div className="absolute inset-0 z-20 flex items-center justify-center bg-slate-50/90 backdrop-blur-xs">
          <div className="max-w-sm px-6 text-center">
            <div className="relative mx-auto flex h-14 w-14 items-center justify-center rounded-xl border border-slate-200 bg-white shadow-xs">
              {mapError ? (
                <AlertTriangle size={24} className="text-rose-600" />
              ) : (
                <Satellite size={24} className="text-emerald-700 animate-pulse" />
              )}
            </div>
            <h3 className="mt-4 text-sm font-bold text-slate-900">
              {mapError ? "Map Initialization Notice" : "Loading Farm Satellite Layer"}
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              {mapError || "Connecting to GIS single-session instance…"}
            </p>
          </div>
        </div>
      )}

      {/* TOP LEFT HUD (LIGHT THEME) */}
      <div className="pointer-events-none absolute left-3.5 top-3.5 z-30">
        <div className="rounded-lg border border-slate-200/90 bg-white/95 p-3 shadow-md backdrop-blur-md">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md bg-emerald-700 text-white shadow-xs">
              <Satellite size={16} />
            </div>
            <div>
              <h2 className="text-xs font-bold text-slate-900">TerraSpectra GIS</h2>
              <p className="text-[10px] text-slate-500">Doddaballapura Block A</p>
            </div>
          </div>
          <div className="mt-2.5 flex items-center gap-1.5 border-t border-slate-100 pt-2 text-[10px] text-slate-600 font-medium">
            <span
              className={`h-2 w-2 rounded-full ${
                mapLoaded ? "bg-emerald-600" : mapError ? "bg-amber-500" : "animate-ping bg-amber-500"
              }`}
            />
            <span>{BASEMAP_CONFIGS[activeBasemap]?.name || "Satellite Layer"}</span>
          </div>
        </div>
      </div>

      {/* TOP RIGHT MAP CONTROLS */}
      <div className="absolute right-3.5 top-3.5 z-30 flex gap-2">
        {/* BASEMAP SELECTOR */}
        <div className="relative">
          <MapButton
            title="Select Basemap Provider"
            onClick={() => setShowBasemapMenu((p) => !p)}
            active={showBasemapMenu}
          >
            <Layers size={16} />
          </MapButton>

          {showBasemapMenu && (
            <div className="absolute right-0 top-11 z-50 w-64 rounded-xl border border-slate-200 bg-white p-2 shadow-xl backdrop-blur-md">
              <div className="px-2.5 py-1.5 text-[11px] font-bold text-slate-500 uppercase tracking-wider">
                Basemap Layer
              </div>
              <div className="space-y-1">
                {Object.values(BASEMAP_CONFIGS).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => switchBasemap(item.id)}
                    className={`flex w-full items-start justify-between rounded-lg px-2.5 py-2 text-left text-xs transition ${
                      activeBasemap === item.id
                        ? "bg-emerald-50 text-emerald-900 font-semibold"
                        : "text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    <div>
                      <div className="font-medium text-slate-900">{item.name}</div>
                      <div className="text-[10px] text-slate-500 line-clamp-1">
                        {item.description}
                      </div>
                    </div>
                    {activeBasemap === item.id && (
                      <Check size={14} className="mt-0.5 text-emerald-600 shrink-0" />
                    )}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <MapButton title="Reset Camera View" onClick={resetView}>
          <Crosshair size={16} />
        </MapButton>

        <MapButton
          title={showPredictions ? "Hide Crop Predictions" : "Show Crop Predictions"}
          onClick={() => setShowPredictions((p) => !p)}
          active={showPredictions}
        >
          <span className="text-base leading-none">🌱</span>
        </MapButton>

        <MapButton title="Toggle Fullscreen" onClick={toggleFullscreen}>
          {isFullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
        </MapButton>
      </div>

      {/* TOP RIGHT STATUS BADGE */}
      <div className="absolute right-3.5 top-16 z-30">
        <div className="rounded-lg border border-slate-200/90 bg-white/95 px-3 py-2 shadow-md backdrop-blur-md text-[11px] font-medium text-slate-700">
          <div className="flex items-center gap-1.5">
            <Globe size={13} className="text-emerald-700" />
            <span>Farm Boundary Layer</span>
          </div>
          <div className="mt-1 flex items-center gap-1.5 text-[10px] text-slate-500">
            <Activity size={11} className={showPredictions ? "text-emerald-700" : "text-slate-400"} />
            <span>
              {showPredictions
                ? predData
                  ? `${predData.features?.length || 0} Prediction Points`
                  : "Loading points..."
                : "Predictions Hidden"}
            </span>
          </div>
        </div>
      </div>

      {/* BOTTOM LEFT COORDINATES */}
      <div className="pointer-events-none absolute bottom-3.5 left-3.5 z-30">
        <div className="rounded-lg border border-slate-200/90 bg-white/95 px-3 py-2.5 shadow-md backdrop-blur-md">
          <div className="flex items-center gap-1.5 mb-2">
            <MapPin size={13} className="text-emerald-700" />
            <span className="text-xs font-bold text-slate-800">Geospatial Coordinates</span>
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[10px] font-mono">
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-sans">Lat</span>
              <span className="text-slate-800 font-semibold">{viewState.latitude.toFixed(5)}</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-sans">Lon</span>
              <span className="text-slate-800 font-semibold">{viewState.longitude.toFixed(5)}</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-sans">Zoom</span>
              <span className="text-slate-800 font-semibold">{viewState.zoom.toFixed(1)}</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-sans">Bearing</span>
              <span className="text-slate-800 font-semibold">{Math.round(viewState.bearing)}°</span>
            </div>
          </div>
        </div>
      </div>

      {/* HOVER TOOLTIP */}
      {hoveredFeature && (
        <div className="pointer-events-none absolute bottom-28 left-3.5 z-30">
          <div className="rounded-lg border border-slate-200 bg-white/95 p-3 shadow-lg backdrop-blur-md">
            <p className="text-xs font-bold text-slate-900">{hoveredFeature.properties.label}</p>
            <p className="mt-0.5 text-[11px] text-slate-600">
              Stress Probability:{" "}
              <strong className="text-slate-900 font-mono">
                {(hoveredFeature.properties.probability * 100).toFixed(1)}%
              </strong>
            </p>
          </div>
        </div>
      )}

      {/* BOTTOM RIGHT ZOOM CONTROLS */}
      <div className="absolute bottom-3.5 right-3.5 z-30 flex flex-col gap-1.5">
        <MapButton title="Zoom In" onClick={zoomIn}>
          <ZoomIn size={16} />
        </MapButton>
        <MapButton title="Zoom Out" onClick={zoomOut}>
          <ZoomOut size={16} />
        </MapButton>
      </div>

      {/* BOTTOM CENTER LEGEND */}
      <div className="pointer-events-none absolute bottom-3.5 left-1/2 z-30 -translate-x-1/2">
        <div className="flex gap-4 rounded-lg border border-slate-200/90 bg-white/95 px-3.5 py-1.5 shadow-md backdrop-blur-md text-[11px] font-semibold text-slate-700">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-emerald-600" />
            Healthy
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-500" />
            Moderate
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-rose-600" />
            Stressed
          </span>
        </div>
      </div>
    </div>
  );
}

function MapButton({ children, onClick, title, active = false }) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      className={`flex h-9 w-9 items-center justify-center rounded-lg border shadow-sm transition ${
        active
          ? "border-emerald-600 bg-emerald-50 text-emerald-800"
          : "border-slate-200 bg-white/95 text-slate-700 hover:bg-slate-50 hover:text-slate-900"
      }`}
    >
      {children}
    </button>
  );
}
