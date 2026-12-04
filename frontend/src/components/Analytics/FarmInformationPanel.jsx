const DEFAULT_FARM = {
  name: "TerraSpectra Demo Farm",
  cropType: "Not specified",
  area: "Not calculated",
  latitude: 13.28221,
  longitude: 77.52263,
  status: "Demo Monitoring",
  lastUpdated: "Awaiting data",
};

function Field({ icon, label, value, className = "" }) {
  return (
    <div
      className={`rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 transition hover:bg-slate-50 ${className}`}
    >
      <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-500">
        <span aria-hidden>{icon}</span>
        {label}
      </div>
      <p className="mt-1 truncate text-sm font-bold text-slate-900">
        {value}
      </p>
    </div>
  );
}

export default function FarmInformationPanel({ farm = DEFAULT_FARM }) {
  return (
    <section className="w-full overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-gradient-to-r from-emerald-800 to-green-700 px-6 py-4 text-white">
        <div className="flex items-center gap-3.5">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-white/20 text-xl backdrop-blur-xs">
            🌾
          </div>
          <div>
            <h3 className="text-base font-bold leading-tight">
              Farm Profile & Sector Data
            </h3>
            <p className="text-xs text-emerald-100">
              Operational parameters and geographical coordinates
            </p>
          </div>
        </div>

        <span className="inline-flex items-center gap-2 rounded-md bg-white/15 px-3 py-1 text-xs font-semibold backdrop-blur-xs">
          <span className="relative flex h-2 w-2">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-lime-300 opacity-75" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-lime-300" />
          </span>
          {farm.status}
        </span>
      </div>

      {/* Details */}
      <div className="grid grid-cols-2 gap-3 p-5 sm:grid-cols-3 lg:grid-cols-6">
        <Field icon="🏡" label="Farm Name" value={farm.name} />
        <Field icon="🌱" label="Crop Type" value={farm.cropType} />
        <Field icon="📐" label="Farm Area" value={farm.area} />
        <Field icon="🧭" label="Latitude" value={farm.latitude} />
        <Field icon="🧭" label="Longitude" value={farm.longitude} />
        <Field icon="📅" label="Last Updated" value={farm.lastUpdated} />
      </div>
    </section>
  );
}
