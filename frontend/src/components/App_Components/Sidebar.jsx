import { NavLink } from "react-router-dom";

const LINKS = [
  { to: "/", label: "Dashboard", icon: "🌾", end: true },
  { to: "/leaf-disease", label: "Leaf Disease Scan", icon: "🍃" },
  { to: "/analytics", label: "Advanced Analytics", icon: "⚡" },
  { to: "/dataset", label: "Dataset & Spectral", icon: "🔬" },
  { to: "/models", label: "Models & Pipeline", icon: "🤖" },
  { to: "/model-evaluation", label: "Model Evaluation", icon: "📈" },
];

const linkClass = ({ isActive }) =>
  `flex items-center gap-3 rounded-lg px-3.5 py-2.5 text-sm font-medium transition ${
    isActive
      ? "bg-emerald-50 text-emerald-800 font-semibold border border-emerald-200/80 shadow-xs"
      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
  }`;

export default function Sidebar() {
  return (
    <aside className="flex h-full w-full flex-col bg-white">
      {/* Brand */}
      <div className="flex items-center gap-3 border-b border-slate-200 px-5 py-4">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-700 text-lg text-white shadow-xs">
          🌱
        </div>
        <div>
          <p className="text-sm font-bold tracking-tight text-slate-900">
            TerraSpectra
          </p>
          <p className="text-[11px] font-medium text-slate-500">Crop Health & HSI Forecasting</p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 space-y-1.5 px-3 py-4">
        <p className="px-3 pb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-400">
          Navigation
        </p>
        {LINKS.map(({ to, label, icon, end }) => (
          <NavLink key={to} to={to} end={end} className={linkClass}>
            <span className="text-base" aria-hidden>
              {icon}
            </span>
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Footer Info */}
      <div className="border-t border-slate-200 px-5 py-3.5 text-[11px] text-slate-500 flex justify-between items-center">
        <span>TerraSpectra v1.3</span>
        <span className="inline-block px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 text-[10px] font-semibold">
          Active
        </span>
      </div>
    </aside>
  );
}
