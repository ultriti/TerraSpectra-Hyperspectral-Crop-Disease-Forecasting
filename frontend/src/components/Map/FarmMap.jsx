import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  Check,
  X,
  Square,
  Camera,
  LoaderCircle,
  Trash2,
} from "lucide-react";

import { farmBoundary, farmSectors, FARM_CENTER } from "../../data/farmData";
import { captureAndAnalyzeMapRegion } from "../../services/api";
import "mapbox-gl/dist/mapbox-gl.css";

// -----------------------------------------------------------------------------
// BASEMAP STYLES DEFINITION
// -----------------------------------------------------------------------------
const BASEMAP_CONFIGS = {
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
          tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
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

function computeApproxAcres(bbox) {
  if (!bbox || bbox.length !== 4) return 0;
  const [west, south, east, north] = bbox;
  const R = 6371000;
  const latMid = (((south + north) / 2) * Math.PI) / 180;
  const h = (((north - south) * Math.PI) / 180) * R;
  const w = (((east - west) * Math.PI) / 180) * R * Math.cos(latMid);
  return Math.abs(w * h) / 4046.8564224;
}

function bboxToGeoJson(bbox) {
  if (!bbox || bbox.length !== 4) return null;
  const [west, south, east, north] = bbox;
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { name: "Selected Region" },
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [west, south],
              [east, south],
              [east, north],
              [west, north],
              [west, south],
            ],
          ],
        },
      },
    ],
  };
}

// -----------------------------------------------------------------------------
// SINGLETON MAP MANAGER (Initializes strictly ONCE across the entire application)
// -----------------------------------------------------------------------------
let globalSharedMap = null;
let globalSharedOverlay = null;
let globalContainerElement = null;
let isMapInitializing = false;
let currentActiveBasemap = "esri";

export default function FarmMap({
  selectedFarmGeoJSON = null,
  onRegionAnalyzed = null,
  externalPredictions = null,
}) {
  const envToken =
    import.meta.env.VITE_MAPBOX_TOKEN ||
    import.meta.env.VITE_MAPBOX_ACCESS_TOKEN;

  const token =
    envToken ||
    "pk.eyJ1IjoiZXhhbXBsZS1tYXAiLCJhIjoiY2x3eGV4YW1wbGUwMDAwMDAwMDAwMDAwIn0.placeholder";

  const mapContainerRef = useRef(null);

  const [activeBasemap, setActiveBasemap] = useState(currentActiveBasemap);
  const [showBasemapMenu, setShowBasemapMenu] = useState(false);
  const [mapLoaded, setMapLoaded] = useState(Boolean(globalSharedMap?.isStyleLoaded?.()));
  const mapLoadedRef = useRef(mapLoaded);
  const [mapError, setMapError] = useState("");
  const [rateLimitWarning, setRateLimitWarning] = useState("");
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Prediction overlay state
  const [showPredictions, setShowPredictions] = useState(false);
  const [predData, setPredData] = useState(null);
  const [hoveredFeature, setHoveredFeature] = useState(null);

  // Sync external timeline/prediction overlay when provided
  useEffect(() => {
    if (externalPredictions) {
      setPredData(externalPredictions);
      setShowPredictions(true);
    }
  }, [externalPredictions]);

  // Interactive Area Selection state
  const [isSelectingArea, setIsSelectingArea] = useState(false);
  const [dragBox, setDragBox] = useState(null); // { startX, startY, currentX, currentY }
  const [selectedBbox, setSelectedBbox] = useState(null); // [west, south, east, north]
  const [selectedScreenRect, setSelectedScreenRect] = useState(null); // { x, y, w, h }
  const [areaName, setAreaName] = useState("Selected Farm Block");
  const [isCapturing, setIsCapturing] = useState(false);
  const [captureError, setCaptureError] = useState("");

  useEffect(() => {
    mapLoadedRef.current = mapLoaded;
  }, [mapLoaded]);

  const [viewState, setViewState] = useState({
    longitude: FARM_CENTER.longitude,
    latitude: FARM_CENTER.latitude,
    zoom: FARM_CENTER.zoom,
    pitch: FARM_CENTER.pitch,
    bearing: FARM_CENTER.bearing,
  });

  // --------------------------------------------------
  // Toggle Mapbox dragPan when Area Selection mode is active
  // --------------------------------------------------
  useEffect(() => {
    if (!globalSharedMap) return;
    if (isSelectingArea) {
      globalSharedMap.dragPan.disable();
    } else {
      globalSharedMap.dragPan.enable();
    }
  }, [isSelectingArea]);

  // --------------------------------------------------
  // Deck.gl Layers Definition
  // --------------------------------------------------
  const selectedRegionGeoJson = useMemo(() => bboxToGeoJson(selectedBbox), [selectedBbox]);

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
        data: selectedFarmGeoJSON || farmBoundary,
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

    if (selectedRegionGeoJson) {
      baseLayers.push(
        new GeoJsonLayer({
          id: "user-selected-bbox",
          data: selectedRegionGeoJson,
          filled: true,
          stroked: true,
          pickable: false,
          getFillColor: [14, 165, 233, 45],
          getLineColor: [2, 132, 199, 255],
          getLineWidth: 3,
          lineWidthMinPixels: 2.5,
        })
      );
    }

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
            if (f.properties.class === 1) return [245, 158, 11, 225];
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
  }, [showPredictions, predData, selectedFarmGeoJSON, selectedRegionGeoJson]);

  // --------------------------------------------------
  // Switch Basemap Handler with Deck.gl re-binding
  // --------------------------------------------------
  const switchBasemap = useCallback((basemapKey, warning = "") => {
    if (!BASEMAP_CONFIGS[basemapKey]) return;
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
  }, [layers]);
  const switchBasemapRef = useRef(switchBasemap);
  useEffect(() => {
    switchBasemapRef.current = switchBasemap;
    currentActiveBasemap = activeBasemap;
  }, [activeBasemap, switchBasemap]);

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
        preserveDrawingBuffer: true, // Required so selected map regions can be cropped & saved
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

      map.on("error", (e) => {
        const errMsg = e.error?.message || String(e.error || "");
        const status = e.error?.status;

        if (
          status === 429 ||
          errMsg.includes("429") ||
          errMsg.includes("Too Many Requests")
        ) {
          console.warn(
            "Mapbox 429 Too Many Requests detected. Switching automatically to resilient Esri Satellite basemap."
          );
          switchBasemapRef.current(
            "esri",
            "Mapbox API rate limit reached (HTTP 429). Automatically using Esri high-res satellite tiles."
          );
          return;
        }

        if (errMsg.includes("abort") || errMsg.includes("canceled")) return;

        console.error("Mapbox notice:", errMsg);
        if (!mapLoadedRef.current) {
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
    } else if (globalSharedMap && !globalSharedMap.isStyleLoaded?.()) {
      globalSharedMap.once("load", () => {
        setMapLoaded(true);
        setMapError("");
      });
    }

    const target = mapContainerRef.current;
    if (globalContainerElement && !target.contains(globalContainerElement)) {
      target.appendChild(globalContainerElement);
      globalSharedMap?.resize();
    }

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

  // ---------------------------------------------------------------------------
  // AREA SELECTION MOUSE HANDLERS
  // ---------------------------------------------------------------------------
  const handlePointerDown = (e) => {
    if (!isSelectingArea || !mapContainerRef.current) return;
    const rect = mapContainerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setDragBox({ startX: x, startY: y, currentX: x, currentY: y });
    setCaptureError("");
  };

  const handlePointerMove = (e) => {
    if (!isSelectingArea || !dragBox || !mapContainerRef.current) return;
    const rect = mapContainerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    setDragBox((prev) => (prev ? { ...prev, currentX: x, currentY: y } : null));
  };

  const handlePointerUp = () => {
    if (!isSelectingArea || !dragBox || !globalSharedMap) return;
    const minX = Math.min(dragBox.startX, dragBox.currentX);
    const maxX = Math.max(dragBox.startX, dragBox.currentX);
    const minY = Math.min(dragBox.startY, dragBox.currentY);
    const maxY = Math.max(dragBox.startY, dragBox.currentY);

    setDragBox(null);

    if (maxX - minX < 18 || maxY - minY < 18) {
      return;
    }

    const sw = globalSharedMap.unproject([minX, maxY]);
    const ne = globalSharedMap.unproject([maxX, minY]);
    const west = Math.min(sw.lng, ne.lng);
    const east = Math.max(sw.lng, ne.lng);
    const south = Math.min(sw.lat, ne.lat);
    const north = Math.max(sw.lat, ne.lat);

    setSelectedBbox([west, south, east, north]);
    setSelectedScreenRect({ x: minX, y: minY, w: maxX - minX, h: maxY - minY });
    setIsSelectingArea(false);
  };

  const clearSelection = () => {
    setSelectedBbox(null);
    setSelectedScreenRect(null);
    setDragBox(null);
    setCaptureError("");
  };

  // ---------------------------------------------------------------------------
  // CAPTURE SATELLITE IMAGE (Mapbox Static API + WebGL Canvas Fallback) & SEND TO BACKEND
  // ---------------------------------------------------------------------------
  const captureFromMapCanvas = () => {
    return new Promise((resolve, reject) => {
      if (!globalSharedMap) return reject(new Error("Map is not initialized"));
      const srcCanvas = globalSharedMap.getCanvas();
      const dpr = window.devicePixelRatio || 1;

      const rect = selectedScreenRect || {
        x: 0,
        y: 0,
        w: srcCanvas.clientWidth,
        h: srcCanvas.clientHeight,
      };

      const sx = Math.max(0, Math.round(rect.x * dpr));
      const sy = Math.max(0, Math.round(rect.y * dpr));
      const sw = Math.max(64, Math.round(rect.w * dpr));
      const sh = Math.max(64, Math.round(rect.h * dpr));

      const outCanvas = document.createElement("canvas");
      outCanvas.width = sw;
      outCanvas.height = sh;
      const ctx = outCanvas.getContext("2d");
      ctx.drawImage(srcCanvas, sx, sy, sw, sh, 0, 0, sw, sh);

      outCanvas.toBlob((blob) => {
        if (!blob) {
          reject(new Error("Failed to export map canvas image."));
        } else {
          resolve(blob);
        }
      }, "image/png");
    });
  };

  const handleCaptureAndSend = async () => {
    if (!selectedBbox) return;
    setIsCapturing(true);
    setCaptureError("");

    const [west, south, east, north] = selectedBbox;
    let imageBlob = null;
    let source = "mapbox_gl_canvas";

    // 1. Try Mapbox Static Images API first if a real token is configured
    if (envToken && !envToken.includes("placeholder")) {
      try {
        const staticUrl = `https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/[${west.toFixed(
          6
        )},${south.toFixed(6)},${east.toFixed(6)},${north.toFixed(
          6
        )}]/800x600@2x?padding=0&access_token=${envToken}`;
        const resp = await fetch(staticUrl);
        if (resp.ok) {
          imageBlob = await resp.blob();
          source = "mapbox_static_api";
        } else {
          console.warn(`Mapbox Static API returned ${resp.status}; falling back to Mapbox GL canvas capture.`);
        }
      } catch (err) {
        console.warn("Mapbox Static API fetch failed; falling back to canvas capture.", err);
      }
    }

    // 2. Fallback to cropping the live Mapbox GL canvas
    if (!imageBlob) {
      try {
        imageBlob = await captureFromMapCanvas();
        source = "mapbox_gl_canvas";
      } catch (err) {
        setIsCapturing(false);
        setCaptureError(err.message || "Could not capture the selected map area.");
        return;
      }
    }

    const previewUrl = URL.createObjectURL(imageBlob);
    const polygon = bboxToGeoJson(selectedBbox);

    // 3. Send captured image + bbox to backend for saving & vegetation analysis
    const res = await captureAndAnalyzeMapRegion({
      imageBlob,
      bbox: selectedBbox,
      areaName: areaName || "Selected Farm Region",
      source,
      zoom: viewState.zoom,
      polygon,
    });

    setIsCapturing(false);

    if (!res.success) {
      setCaptureError(res.error || "Failed to send region image to backend.");
      return;
    }

    // Render returned GeoJSON predictions directly on the map
    if (res.data?.geojson_predictions) {
      setPredData(res.data.geojson_predictions);
      setShowPredictions(true);
    }

    if (onRegionAnalyzed) {
      onRegionAnalyzed({
        ...res.data,
        localPreviewUrl: previewUrl,
      });
    }
  };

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

  const approxAcres = selectedBbox ? computeApproxAcres(selectedBbox) : 0;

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

      {/* INTERACTIVE AREA SELECTION OVERLAY */}
      {isSelectingArea && (
        <div
          onMouseDown={handlePointerDown}
          onMouseMove={handlePointerMove}
          onMouseUp={handlePointerUp}
          className="absolute inset-0 z-25 cursor-crosshair bg-slate-900/10"
        >
          {dragBox && (
            <div
              className="pointer-events-none absolute border-2 border-sky-500 bg-sky-400/20 shadow-sm"
              style={{
                left: Math.min(dragBox.startX, dragBox.currentX),
                top: Math.min(dragBox.startY, dragBox.currentY),
                width: Math.abs(dragBox.currentX - dragBox.startX),
                height: Math.abs(dragBox.currentY - dragBox.startY),
              }}
            />
          )}
        </div>
      )}

      {/* SELECTION MODE PROMPT */}
      {isSelectingArea && (
        <div className="pointer-events-none absolute top-3.5 left-1/2 z-40 -translate-x-1/2">
          <div className="flex items-center gap-2 rounded-full border border-sky-200 bg-white/95 px-4 py-1.5 text-xs font-semibold text-sky-900 shadow-md backdrop-blur-md">
            <Square size={14} className="text-sky-600" />
            <span>Click and drag a rectangle over the farm area to select it</span>
          </div>
        </div>
      )}

      {/* SELECTED AREA ACTION BAR */}
      {selectedBbox && !isSelectingArea && (
        <div className="absolute top-3.5 left-1/2 z-40 -translate-x-1/2 w-[92%] max-w-xl">
          <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-xl border border-slate-200 bg-white/95 px-3.5 py-2.5 shadow-lg backdrop-blur-md">
            <div className="flex items-center gap-2 min-w-0">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-sky-50 text-sky-700 border border-sky-200">
                <Square size={15} />
              </div>
              <div className="min-w-0">
                <input
                  type="text"
                  value={areaName}
                  onChange={(e) => setAreaName(e.target.value)}
                  className="w-40 sm:w-48 truncate rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-bold text-slate-900 focus:border-emerald-500 focus:outline-none"
                  placeholder="Area name..."
                />
                <p className="mt-0.5 text-[10px] font-mono text-slate-500">
                  ~{approxAcres.toFixed(2)} acres · [{selectedBbox.map((v) => v.toFixed(4)).join(", ")}]
                </p>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleCaptureAndSend}
                disabled={isCapturing}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-emerald-800 disabled:opacity-60"
              >
                {isCapturing ? (
                  <>
                    <LoaderCircle size={13} className="animate-spin" />
                    Saving & Analyzing…
                  </>
                ) : (
                  <>
                    <Camera size={13} />
                    Save & Send to Backend
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={clearSelection}
                title="Clear Selection"
                className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-500 hover:bg-slate-50 hover:text-rose-600"
              >
                <Trash2 size={14} />
              </button>
            </div>
          </div>
          {captureError && (
            <div className="mt-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-800 shadow-sm">
              {captureError}
            </div>
          )}
        </div>
      )}

      {/* RATE LIMIT / FALLBACK NOTIFICATION BANNER */}
      {rateLimitWarning && !selectedBbox && !isSelectingArea && (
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
        {/* DRAW / SELECT AREA TOOL */}
        <MapButton
          title={isSelectingArea ? "Cancel Area Selection" : "Select Area on Map"}
          onClick={() => {
            setIsSelectingArea((p) => !p);
            setDragBox(null);
          }}
          active={isSelectingArea}
        >
          <Square size={16} />
        </MapButton>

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

        {predData && (
          <MapButton
            title={showPredictions ? "Hide RGB Index Preview" : "Show RGB Index Preview"}
            onClick={() => setShowPredictions((p) => !p)}
            active={showPredictions}
          >
            <span className="text-base leading-none">🌱</span>
          </MapButton>
        )}

        <MapButton title="Toggle Fullscreen" onClick={toggleFullscreen}>
          {isFullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
        </MapButton>
      </div>

      {/* TOP RIGHT STATUS BADGE */}
      <div className="absolute right-3.5 top-16 z-30">
        <div className="rounded-lg border border-slate-200/90 bg-white/95 px-3 py-2 shadow-md backdrop-blur-md text-[11px] font-medium text-slate-700">
          <div className="flex items-center gap-1.5">
            <Globe size={13} className="text-emerald-700" />
            <span>Map capture preview</span>
          </div>
          <div className="mt-1 flex items-center gap-1.5 text-[10px] text-slate-500">
            <Activity size={11} className={showPredictions ? "text-emerald-700" : "text-slate-400"} />
            <span>
              {!predData
                ? "No RGB analysis has been run"
                : showPredictions
                  ? `${predData.features?.length || 0} RGB index sample points`
                  : "RGB preview hidden"}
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
            {Number.isFinite(hoveredFeature.properties.exg) && (
              <p className="mt-0.5 text-[11px] text-slate-600">
                RGB ExG index:{" "}
                <strong className="text-slate-900 font-mono">
                  {hoveredFeature.properties.exg.toFixed(3)}
                </strong>
              </p>
            )}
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
