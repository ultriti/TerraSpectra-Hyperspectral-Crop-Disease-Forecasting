import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FileImage,
  FileText,
  LoaderCircle,
  MapPin,
  Satellite,
  Upload,
} from "lucide-react";

import StressPredictionMap from "../Map/StressPredictionMap";
import { fetchCropModels, runSentinel2ScenePrediction } from "../../services/api";

const MODEL_NAMES = {
  pearl_millet: "Pearl Millet UAV",
  hyperion: "Hyperion",
  sentinel2: "Sentinel-2",
};

const VARIANT_NAMES = {
  random_forest: "Random Forest",
  xgboost: "XGBoost",
  cnn2d: "2D CNN",
};

function polygonFeatures(payload) {
  let features = [];
  if (payload?.type === "FeatureCollection" && Array.isArray(payload.features)) {
    features = payload.features;
  } else if (payload?.type === "Feature") {
    features = [payload];
  } else if (["Polygon", "MultiPolygon"].includes(payload?.type)) {
    features = [{ type: "Feature", properties: {}, geometry: payload }];
  }

  return features
    .filter((feature) =>
      ["Polygon", "MultiPolygon"].includes(feature?.geometry?.type)
    )
    .map((feature, index) => ({
      ...feature,
      properties: {
        ...feature.properties,
        name:
          feature.properties?.name ||
          feature.properties?.farm_name ||
          feature.properties?.id ||
          `Farm area ${index + 1}`,
      },
    }));
}

function FileField({ label, help, accept, file, onChange, icon: Icon }) {
  return (
    <label className="block rounded-lg border border-slate-200 bg-white p-4">
      <span className="flex items-center gap-2 text-sm font-semibold text-slate-800">
        <Icon size={16} className="text-emerald-700" />
        {label}
      </span>
      <span className="mt-1 block text-xs leading-5 text-slate-500">{help}</span>
      <input
        className="mt-3 block w-full cursor-pointer text-sm text-slate-600 file:mr-3 file:rounded-md file:border-0 file:bg-emerald-50 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-emerald-800 hover:file:bg-emerald-100"
        type="file"
        accept={accept}
        onChange={onChange}
      />
      {file && (
        <span className="mt-2 block truncate text-xs font-medium text-slate-700">
          {file.name}
        </span>
      )}
    </label>
  );
}

export default function FarmStressAnalysis() {
  const [inventory, setInventory] = useState(null);
  const [inventoryError, setInventoryError] = useState("");
  const [modelName, setModelName] = useState("random_forest");
  const [boundaryFile, setBoundaryFile] = useState(null);
  const [farmFeatures, setFarmFeatures] = useState([]);
  const [selectedFarmIndex, setSelectedFarmIndex] = useState("");
  const [sceneFile, setSceneFile] = useState(null);
  const [cloudMaskFile, setCloudMaskFile] = useState(null);
  const [metadataXmlFile, setMetadataXmlFile] = useState(null);
  const [cloudType, setCloudType] = useState("SCL");
  const [analysis, setAnalysis] = useState(null);
  const [analysisError, setAnalysisError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    fetchCropModels().then((result) => {
      if (!active) return;
      if (result.success) {
        setInventory(result.data.models || []);
        setInventoryError("");
      } else {
        setInventoryError(result.error || "Could not read model readiness.");
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const selectedFarm = farmFeatures[Number(selectedFarmIndex)] || null;
  const sentinelModel = inventory?.find((model) => model.id === "sentinel2");
  const selectedModelReady = Boolean(sentinelModel?.model_variants?.[modelName]);
  const selectedFarmGeoJSON = useMemo(
    () =>
      selectedFarm
        ? { type: "FeatureCollection", features: [selectedFarm] }
        : null,
    [selectedFarm]
  );

  const onBoundaryChange = async (event) => {
    const file = event.target.files?.[0] || null;
    setBoundaryFile(file);
    setFarmFeatures([]);
    setSelectedFarmIndex("");
    setAnalysis(null);
    setAnalysisError("");
    if (!file) return;

    try {
      const features = polygonFeatures(JSON.parse(await file.text()));
      if (features.length === 0) {
        throw new Error("GeoJSON must contain at least one Polygon or MultiPolygon.");
      }
      setFarmFeatures(features);
      setSelectedFarmIndex("0");
    } catch (error) {
      setAnalysisError(error.message || "Could not read the farm boundary GeoJSON.");
    }
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (
      !selectedFarm ||
      !sceneFile ||
      !cloudMaskFile ||
      !metadataXmlFile ||
      !selectedModelReady
    ) {
      return;
    }

    setIsSubmitting(true);
    setAnalysis(null);
    setAnalysisError("");
    const safeName = String(selectedFarm.properties?.name || "farm-area")
      .replace(/[^a-z0-9-_]+/gi, "-")
      .replace(/^-+|-+$/g, "");
    const selectedBoundaryFile = new File(
      [JSON.stringify(selectedFarm)],
      `${safeName || "farm-area"}.geojson`,
      { type: "application/geo+json" }
    );
    const result = await runSentinel2ScenePrediction(modelName, {
      sceneFile,
      cloudMaskFile,
      farmBoundaryFile: selectedBoundaryFile,
      metadataXmlFile,
      cloudType,
    });
    setIsSubmitting(false);
    if (!result.success) {
      setAnalysisError(result.error || "Farm stress analysis failed.");
      return;
    }
    setAnalysis(result.data);
  };

  const summary = analysis?.summary;
  const classRows = summary
    ? Object.entries(summary.class_counts).map(([label, count]) => ({
        label,
        count,
        percentage: summary.class_percentages[label] ?? 0,
        acres: summary.area_acres_by_class[label] ?? 0,
        color: analysis.class_colors[label] ?? "#64748b",
      }))
    : [];
  const stressedAcres = classRows
    .filter((row) => row.label !== analysis?.class_mapping?.[0])
    .reduce((total, row) => total + row.acres, 0);

  return (
    <section className="space-y-5">
      <header className="rounded-xl border border-emerald-100 bg-gradient-to-r from-emerald-50 to-white p-5 sm:p-6">
        <div className="flex items-start gap-3">
          <div className="rounded-lg bg-emerald-700 p-2.5 text-white">
            <Satellite size={20} />
          </div>
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.14em] text-emerald-800">
              Sentinel-2 · Field inference
            </p>
            <h1 className="mt-1 text-xl font-extrabold text-slate-900 sm:text-2xl">
              Farm water-stress analysis
            </h1>
            <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-600">
              Choose a farm polygon and its aligned Sentinel-2 L2A inputs. The backend
              applies the cloud mask and product scaling before running the selected
              checkpoint.
            </p>
          </div>
        </div>
      </header>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.35fr)_minmax(280px,0.65fr)]">
        <form
          onSubmit={handleSubmit}
          className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
        >
          <div>
            <h2 className="text-base font-bold text-slate-900">Select farm and imagery</h2>
            <p className="mt-1 text-xs leading-5 text-slate-500">
              GeoJSON must use longitude/latitude coordinates. Use a single 20 m stacked
              GeoTIFF with named Sentinel-2 bands, its matching SCL/QA60 mask, and the
              product metadata XML.
            </p>
          </div>

          <FileField
            label="Farm boundary"
            help="Upload a GeoJSON Polygon or MultiPolygon. If it contains several farms, select one below."
            accept=".geojson,.json,application/geo+json,application/json"
            file={boundaryFile}
            onChange={onBoundaryChange}
            icon={MapPin}
          />

          {farmFeatures.length > 0 && (
            <label className="block text-sm font-medium text-slate-700">
              Farm area
              <select
                className="mt-1.5 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
                value={selectedFarmIndex}
                onChange={(event) => {
                  setSelectedFarmIndex(event.target.value);
                  setAnalysis(null);
                  setAnalysisError("");
                }}
              >
                {farmFeatures.map((feature, index) => (
                  <option key={`${feature.properties.name}-${index}`} value={index}>
                    {feature.properties.name}
                  </option>
                ))}
              </select>
            </label>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <FileField
              label="Sentinel-2 scene"
              help="Stacked GeoTIFF; band descriptions must match model band order."
              accept=".tif,.tiff,image/tiff"
              file={sceneFile}
              onChange={(event) => {
                setSceneFile(event.target.files?.[0] || null);
                setAnalysis(null);
              }}
              icon={FileImage}
            />
            <FileField
              label="Cloud mask"
              help="Aligned SCL classification or QA60 bitmask GeoTIFF."
              accept=".tif,.tiff,image/tiff"
              file={cloudMaskFile}
              onChange={(event) => {
                setCloudMaskFile(event.target.files?.[0] || null);
                setAnalysis(null);
              }}
              icon={FileImage}
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <FileField
              label="L2A product metadata"
              help="Upload the matching MTD_MSIL2A.xml for quantification and band offsets."
              accept=".xml,text/xml,application/xml"
              file={metadataXmlFile}
              onChange={(event) => {
                setMetadataXmlFile(event.target.files?.[0] || null);
                setAnalysis(null);
              }}
              icon={FileText}
            />
            <label className="block rounded-lg border border-slate-200 bg-white p-4 text-sm font-semibold text-slate-800">
              Mask format
              <span className="mt-1 block text-xs font-normal leading-5 text-slate-500">
                Choose the classification scheme used by the uploaded mask.
              </span>
              <select
                className="mt-3 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm font-normal"
                value={cloudType}
                onChange={(event) => setCloudType(event.target.value)}
              >
                <option value="SCL">SCL</option>
                <option value="QA60">QA60</option>
              </select>
            </label>
          </div>

          <label className="block text-sm font-medium text-slate-700">
            Sentinel-2 model
            <select
              className="mt-1.5 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
              value={modelName}
              onChange={(event) => setModelName(event.target.value)}
            >
              {Object.entries(VARIANT_NAMES).map(([id, name]) => (
                <option key={id} value={id} disabled={!sentinelModel?.model_variants?.[id]}>
                  {name}
                  {sentinelModel?.model_variants?.[id] ? "" : " — checkpoint unavailable"}
                </option>
              ))}
            </select>
          </label>

          {inventoryError && (
            <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
              Model readiness check failed: {inventoryError}
            </div>
          )}

          {inventory && !selectedModelReady && (
            <div className="flex gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
              <AlertTriangle size={17} className="mt-0.5 shrink-0" />
              <p>
                No trained Sentinel-2 checkpoint is installed for this model. Inference is
                disabled until verified weights are available; synthetic demo labels are
                not used.
              </p>
            </div>
          )}

          {analysisError && (
            <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
              {analysisError}
            </div>
          )}

          <button
            type="submit"
            disabled={
              isSubmitting ||
              !selectedFarm ||
              !sceneFile ||
              !cloudMaskFile ||
              !metadataXmlFile ||
              !selectedModelReady
            }
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-700 px-4 py-3 text-sm font-semibold text-white transition hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {isSubmitting ? (
              <>
                <LoaderCircle size={17} className="animate-spin" />
                Processing scene and running inference…
              </>
            ) : (
              <>
                <Activity size={17} />
                Run farm stress analysis
              </>
            )}
          </button>
        </form>

        <aside className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-base font-bold text-slate-900">Model availability</h2>
          <p className="mt-1 text-xs leading-5 text-slate-500">
            Inference is enabled only when the corresponding model checkpoint is installed.
          </p>
          <div className="mt-4 space-y-3">
            {inventory ? (
              inventory.map((model) => (
                <div key={model.id} className="flex items-start justify-between gap-3 border-b border-slate-100 pb-3 last:border-0">
                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      {MODEL_NAMES[model.id] || model.id}
                    </p>
                    <p className="mt-0.5 text-xs text-slate-500">{model.task}</p>
                    {model.unavailable_reason && !model.ready && (
                      <p className="mt-1 text-xs leading-5 text-amber-800">{model.unavailable_reason}</p>
                    )}
                  </div>
                  <span
                    className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-1 text-[11px] font-semibold ${
                      model.ready
                        ? "bg-emerald-50 text-emerald-800"
                        : "bg-slate-100 text-slate-600"
                    }`}
                  >
                    {model.ready ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
                    {model.ready ? "Ready" : "Unavailable"}
                  </span>
                </div>
              ))
            ) : (
              <p className="text-sm text-slate-500">
                {inventoryError || "Checking installed model checkpoints…"}
              </p>
            )}
          </div>
          <div className="mt-4 rounded-lg bg-slate-50 p-3 text-xs leading-5 text-slate-600">
            Pearl Millet and Hyperion expose hyperspectral patch inference. The georeferenced
            farm stress map uses a Sentinel-2 scene model.
          </div>
        </aside>
      </div>

      {selectedFarmGeoJSON ? (
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
          <header className="border-b border-slate-100 px-5 py-4">
            <h2 className="font-bold text-slate-900">
              {analysis ? "Water-stress prediction map" : "Selected farm area"}
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              {analysis
                ? `Generated from ${VARIANT_NAMES[analysis.model_variant]} inference on the uploaded scene.`
                : "Confirm the boundary and imagery before running inference."}
            </p>
          </header>
          <div className="h-[55vh] min-h-[360px]">
            <StressPredictionMap
              selectedFarmGeoJSON={selectedFarmGeoJSON}
              predictionOverlay={analysis?.map_overlay || null}
            />
          </div>
        </section>
      ) : (
        <div className="flex min-h-56 items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 px-6 text-center">
          <div>
            <Upload size={23} className="mx-auto text-slate-400" />
            <p className="mt-2 text-sm font-semibold text-slate-700">Select a farm boundary to preview the area</p>
            <p className="mt-1 text-xs text-slate-500">The map will not show predictions until a trained model returns real results.</p>
          </div>
        </div>
      )}

      {summary && (
        <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div>
            <h2 className="text-base font-bold text-slate-900">Analysis statistics</h2>
            <p className="mt-1 text-xs text-slate-500">
              Computed from valid, cloud-screened prediction pixels in the selected farm.
            </p>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Statistic label="Water-stressed area" value={`${stressedAcres.toFixed(2)} ac`} />
            <Statistic label="Stress pixels" value={`${summary.water_stress_percent}%`} />
            <Statistic label="Mapped area" value={`${summary.total_mapped_acres.toFixed(2)} ac`} />
            <Statistic label="Mean confidence" value={`${(summary.mean_confidence * 100).toFixed(1)}%`} />
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="py-2 pr-3 font-semibold">Class</th>
                  <th className="py-2 pr-3 font-semibold">Pixels</th>
                  <th className="py-2 pr-3 font-semibold">Share</th>
                  <th className="py-2 font-semibold">Area</th>
                </tr>
              </thead>
              <tbody>
                {classRows.map((row) => (
                  <tr key={row.label} className="border-b border-slate-100 last:border-0">
                    <td className="py-3 pr-3 font-medium text-slate-800">
                      <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ backgroundColor: row.color }} />
                      {row.label}
                    </td>
                    <td className="py-3 pr-3 text-slate-600">{row.count.toLocaleString()}</td>
                    <td className="py-3 pr-3 text-slate-600">{row.percentage.toFixed(2)}%</td>
                    <td className="py-3 text-slate-600">{row.acres.toFixed(4)} ac</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-500">
            Prediction coverage: {summary.prediction_coverage_percent}% of valid pixels in the farm.
            Results exclude cloudy/nodata pixels and patches below the model validity threshold.
          </p>
        </section>
      )}
    </section>
  );
}

function Statistic({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-100 bg-slate-50 p-4">
      <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-1 text-xl font-bold text-slate-900">{value}</p>
    </div>
  );
}
