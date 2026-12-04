import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Cpu,
  FileImage,
  History,
  Leaf,
  LoaderCircle,
  RefreshCw,
  Sparkles,
  UploadCloud,
  Video,
  VideoOff,
} from "lucide-react";

import Sidebar from "../components/App_Components/Sidebar";
import { predictPlantHealth } from "../services/api";

const SEVERITY_BADGES = {
  NONE: "border-emerald-200 bg-emerald-50 text-emerald-800",
  MODERATE: "border-amber-200 bg-amber-50 text-amber-800",
  HIGH: "border-orange-200 bg-orange-50 text-orange-800",
  CRITICAL: "border-rose-200 bg-rose-50 text-rose-800",
};

export default function LeafDiseasePage() {
  const [inputMode, setInputMode] = useState("upload"); // "upload" | "camera"
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [scanHistory, setScanHistory] = useState([]);

  // Camera state
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);

  // Stop webcam stream helper
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  };

  // Cleanup camera on unmount or mode switch
  useEffect(() => {
    return () => stopCamera();
  }, []);

  const startCamera = async () => {
    setCameraError("");
    setErrorMsg("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      // Attach stream after state renders video element
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 50);
    } catch (err) {
      setCameraError(
        err?.message ||
          "Could not access camera. Please allow camera permissions or use image upload."
      );
      setCameraActive(false);
    }
  };

  const handleModeSwitch = (mode) => {
    setInputMode(mode);
    setErrorMsg("");
    setCameraError("");
    if (mode === "upload") {
      stopCamera();
    } else {
      startCamera();
    }
  };

  const captureFromCamera = () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, width, height);

    canvas.toBlob((blob) => {
      if (!blob) {
        setCameraError("Failed to capture frame from camera.");
        return;
      }
      const file = new File([blob], `leaf_capture_${Date.now()}.png`, {
        type: "image/png",
      });
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(blob));
      setResult(null);
      setErrorMsg("");
      stopCamera();
      setInputMode("upload");
    }, "image/png");
  };

  const handleFileSelected = (file) => {
    if (!file || !file.type.startsWith("image/")) {
      setErrorMsg("Please select a valid image file (PNG, JPG, WEBP).");
      return;
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setErrorMsg("");
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) handleFileSelected(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileSelected(file);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setErrorMsg("");
    setResult(null);

    const res = await predictPlantHealth(selectedFile);
    setIsAnalyzing(false);

    if (!res.success) {
      setErrorMsg(
        res.error || "Prediction failed. Ensure the FastAPI backend is running on port 8000."
      );
      return;
    }

    setResult(res.data);
    setScanHistory((prev) => [
      {
        id: Date.now(),
        fileName: selectedFile.name,
        previewUrl,
        ...res.data,
      },
      ...prev.slice(0, 5),
    ]);
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMsg("");
  };

  return (
    <div className="flex flex-row min-h-screen bg-slate-50">
      <div className="sidebarFrame">
        <Sidebar />
      </div>

      <div className="mainFrame bg-slate-50 flex flex-col overflow-y-auto">
        <main className="mx-auto flex w-full max-w-7xl flex-col gap-6 p-5 sm:p-8">
          {/* Header */}
          <header className="rounded-xl border border-emerald-100 bg-gradient-to-r from-emerald-50 to-white p-5 sm:p-6">
            <div className="flex items-start gap-3">
              <div className="rounded-lg bg-emerald-700 p-2.5 text-white shadow-xs">
                <Leaf size={20} />
              </div>
              <div>
                <p className="text-xs font-bold uppercase tracking-[0.14em] text-emerald-800">
                  Keras CNN · Plant Pathology Classifier
                </p>
                <h1 className="mt-1 text-xl font-extrabold text-slate-900 sm:text-2xl">
                  Leaf Disease Detection &amp; Live Camera Scan
                </h1>
                <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-600">
                  Upload a leaf photograph or capture a live image using your camera. The image is
                  sent to <code className="rounded bg-emerald-100/70 px-1.5 py-0.5 text-xs font-mono text-emerald-900">POST /predict_plant_health</code> using the trained Keras CNN model (<code className="text-xs font-mono">plant_status_detector_v3.1.keras</code>) across 15 crop disease &amp; healthy classes.
                </p>
              </div>
            </div>
          </header>

          {/* Main Grid */}
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Left: Upload / Live Camera Panel */}
            <section className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <h2 className="text-base font-bold text-slate-900">Capture or Upload Leaf Image</h2>
                <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-1">
                  <button
                    type="button"
                    onClick={() => handleModeSwitch("upload")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                      inputMode === "upload"
                        ? "bg-white text-emerald-800 shadow-xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <UploadCloud size={14} />
                    Upload File
                  </button>
                  <button
                    type="button"
                    onClick={() => handleModeSwitch("camera")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                      inputMode === "camera"
                        ? "bg-white text-emerald-800 shadow-xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <Camera size={14} />
                    Live Camera
                  </button>
                </div>
              </div>

              {inputMode === "camera" ? (
                <div className="space-y-3">
                  <div className="relative flex h-72 items-center justify-center overflow-hidden rounded-xl border border-slate-200 bg-slate-900">
                    {cameraActive ? (
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="px-6 text-center text-slate-300">
                        <VideoOff size={32} className="mx-auto mb-2 text-slate-400" />
                        <p className="text-xs font-medium">
                          {cameraError || "Starting camera feed…"}
                        </p>
                      </div>
                    )}
                  </div>

                  {cameraError && (
                    <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                      {cameraError}
                    </div>
                  )}

                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={!cameraActive}
                      onClick={captureFromCamera}
                      className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-emerald-700 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-300"
                    >
                      <Camera size={16} />
                      Capture Leaf Photo
                    </button>
                    <button
                      type="button"
                      onClick={() => handleModeSwitch("upload")}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50"
                    >
                      <Video size={16} />
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <div className="space-y-4">
                  <div
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={handleDrop}
                    onClick={() => fileInputRef.current?.click()}
                    className="group relative flex h-72 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/70 p-4 text-center transition hover:border-emerald-500 hover:bg-emerald-50/30"
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      onChange={handleFileChange}
                      className="hidden"
                    />
                    {previewUrl ? (
                      <>
                        <img
                          src={previewUrl}
                          alt="Leaf preview"
                          className="max-h-full max-w-full rounded-lg object-contain shadow-xs"
                        />
                        <div className="mt-2 inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white/95 px-3 py-1 text-xs font-medium text-slate-700 shadow-xs">
                          <FileImage size={13} className="text-emerald-700" />
                          <span className="max-w-[220px] truncate">{selectedFile?.name}</span>
                        </div>
                      </>
                    ) : (
                      <div>
                        <UploadCloud
                          size={38}
                          className="mx-auto text-slate-400 transition group-hover:text-emerald-700"
                        />
                        <p className="mt-3 text-sm font-semibold text-slate-800">
                          Click to upload or drag &amp; drop a leaf image
                        </p>
                        <p className="mt-1 text-xs text-slate-500">
                          Supports PNG, JPG, JPEG, WEBP (resized to 256×256 RGB)
                        </p>
                      </div>
                    )}
                  </div>

                  {errorMsg && (
                    <div
                      role="alert"
                      className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800"
                    >
                      <AlertTriangle size={15} className="mt-0.5 shrink-0" />
                      <span>{errorMsg}</span>
                    </div>
                  )}

                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={!selectedFile || isAnalyzing}
                      onClick={handleAnalyze}
                      className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-emerald-700 px-4 py-3 text-sm font-semibold text-white shadow-xs transition hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-300"
                    >
                      {isAnalyzing ? (
                        <>
                          <LoaderCircle size={17} className="animate-spin" />
                          Analyzing Leaf with CNN Model…
                        </>
                      ) : (
                        <>
                          <Sparkles size={17} />
                          Predict Plant Disease
                        </>
                      )}
                    </button>
                    {selectedFile && (
                      <button
                        type="button"
                        onClick={handleReset}
                        title="Clear image"
                        className="inline-flex items-center justify-center rounded-lg border border-slate-200 bg-white px-3.5 text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                      >
                        <RefreshCw size={16} />
                      </button>
                    )}
                  </div>
                </div>
              )}
            </section>

            {/* Right: Prediction Results Panel */}
            <section className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              {!result ? (
                <div className="flex h-full min-h-[340px] flex-col items-center justify-center text-center px-6">
                  <div className="flex h-14 w-14 items-center justify-center rounded-xl border border-slate-200 bg-slate-50 text-slate-400">
                    <Cpu size={26} />
                  </div>
                  <h3 className="mt-4 text-sm font-bold text-slate-800">
                    Awaiting Leaf Image Input
                  </h3>
                  <p className="mt-1 max-w-sm text-xs leading-5 text-slate-500">
                    Upload a crop leaf image or snap a photo with the live camera, then click{" "}
                    <strong>Predict Plant Disease</strong> to run inference on the backend Keras model.
                  </p>
                </div>
              ) : (
                <div className="space-y-5">
                  {/* Status & Confidence */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
                    <div className="flex items-center gap-2">
                      {result.is_healthy ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-800">
                          <CheckCircle2 size={14} />
                          HEALTHY
                        </span>
                      ) : (
                        <span
                          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-bold ${
                            SEVERITY_BADGES[result.severity] || SEVERITY_BADGES.MODERATE
                          }`}
                        >
                          <AlertTriangle size={14} />
                          {result.severity || "DISEASE"} DETECTED
                        </span>
                      )}
                      <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-700">
                        {result.crop}
                      </span>
                    </div>
                    <div className="text-sm font-semibold text-slate-700">
                      Confidence:{" "}
                      <span className="font-mono font-bold text-slate-900">
                        {result.confidence}%
                      </span>
                    </div>
                  </div>

                  {/* Disease Name + Progress Bar */}
                  <div>
                    <h2 className="text-xl font-extrabold text-slate-900">
                      {result.display_name || result.desease_name}
                    </h2>
                    <div className="mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${
                          result.is_healthy ? "bg-emerald-600" : "bg-rose-600"
                        }`}
                        style={{ width: `${Math.min(100, Math.max(2, result.confidence))}%` }}
                      />
                    </div>
                  </div>

                  {/* Metadata Tiles */}
                  <div className="grid grid-cols-3 gap-3">
                    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                      <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                        Class Index
                      </p>
                      <p className="mt-1 text-sm font-bold font-mono text-slate-900">
                        #{result.prediction}
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                      <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                        Lead Time
                      </p>
                      <p className="mt-1 text-xs font-bold text-slate-900">
                        {result.lead_time || "N/A"}
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                      <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                        Resolution
                      </p>
                      <p className="mt-1 text-sm font-bold font-mono text-slate-900">
                        {result.input_resolution || "256x256"}
                      </p>
                    </div>
                  </div>

                  {/* Top-3 Predictions */}
                  {Array.isArray(result.top_predictions) && result.top_predictions.length > 0 && (
                    <div className="space-y-2">
                      <p className="text-xs font-bold uppercase tracking-wider text-slate-500">
                        Top Class Probabilities
                      </p>
                      <div className="space-y-2">
                        {result.top_predictions.map((item) => (
                          <div key={item.class_id} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className="font-medium text-slate-700 truncate pr-2">
                                {item.display_name}
                              </span>
                              <span className="font-mono font-semibold text-slate-900">
                                {item.confidence}%
                              </span>
                            </div>
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                              <div
                                className="h-full rounded-full bg-emerald-600/80"
                                style={{ width: `${Math.min(100, item.confidence)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Recommendation */}
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                    <p className="text-xs font-bold uppercase tracking-wider text-slate-700">
                      Agronomic Recommendation ({result.mapped_sector})
                    </p>
                    <p className="mt-1.5 text-sm leading-6 text-slate-700">
                      {result.recommendation}
                    </p>
                  </div>
                </div>
              )}
            </section>
          </div>

          {/* Recent Scans History */}
          {scanHistory.length > 0 && (
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
                <History size={16} className="text-emerald-700" />
                <h2 className="text-sm font-bold text-slate-900">
                  Recent Leaf Scans ({scanHistory.length})
                </h2>
              </div>
              <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {scanHistory.map((scan) => (
                  <div
                    key={scan.id}
                    className="flex items-center gap-3 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5"
                  >
                    <img
                      src={scan.previewUrl}
                      alt={scan.display_name}
                      className="h-14 w-14 shrink-0 rounded border border-slate-200 object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-bold text-slate-900">
                        {scan.display_name}
                      </p>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        Confidence: <strong className="text-slate-800">{scan.confidence}%</strong>
                      </p>
                      <span
                        className={`mt-1 inline-block rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                          scan.is_healthy
                            ? "bg-emerald-50 text-emerald-700"
                            : "bg-rose-50 text-rose-700"
                        }`}
                      >
                        {scan.is_healthy ? "Healthy" : scan.severity}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
