"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Activity, Compass, Download, Layers, Waves } from "lucide-react";
import CounterfactualPanel from "@/components/CounterfactualPanel";
import DiagnosticsPanel from "@/components/DiagnosticsPanel";
import OceanHeatmapCanvas from "@/components/OceanHeatmapCanvas";
import TransectCanvas from "@/components/TransectCanvas";
import VerticalProfileChart from "@/components/VerticalProfileChart";
import {
  LAYER_CATALOG,
  type BenchmarkResponse,
  type HealthResponse,
  type MapLayer,
  type MetaResponse,
  type ProfileResponse,
  type SimulateResponse,
  type SliceResponse,
  type TransectResponse,
} from "@/lib/types";

const PRESET_POINTS = [
  { label: "Bay of Bengal Plume (17.5°N, 88.5°E)", lat: 17.5, lon: 88.5 },
  { label: "Central BoB Eddy (14.5°N, 86.0°E)", lat: 14.5, lon: 86.0 },
  { label: "Arabian Sea Core (15.25°N, 65.0°E)", lat: 15.25, lon: 65.0 },
  { label: "Somali Upwelling Margin (11.0°N, 55.0°E)", lat: 11.0, lon: 55.0 },
  { label: "Equatorial IO (6.5°N, 78.0°E)", lat: 6.5, lon: 78.0 },
];

export default function OceanEmbedDashboard() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResponse | null>(null);
  const [dayIdx, setDayIdx] = useState<number>(27);
  const [depthIdx, setDepthIdx] = useState<number>(5); // 50 m default thermocline/barrier layer
  const [layer, setLayer] = useState<MapLayer>("temp");
  const [selectedLat, setSelectedLat] = useState<number>(17.5);
  const [selectedLon, setSelectedLon] = useState<number>(88.5);
  const [transectAxis, setTransectAxis] = useState<"lat" | "lon">("lat");
  const [transectMetric, setTransectMetric] = useState<"temp" | "argo_delta" | "uncertainty">("temp");

  const [sliceData, setSliceData] = useState<SliceResponse | null>(null);
  const [profileData, setProfileData] = useState<ProfileResponse | null>(null);
  const [transectData, setTransectData] = useState<TransectResponse | null>(null);
  const [perturb, setPerturb] = useState<{ sst: number; sss: number; wind: number }>({
    sst: 0,
    sss: 0,
    wind: 0,
  });
  const [simData, setSimData] = useState<SimulateResponse | null>(null);
  const [simLoading, setSimLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const exportProfileCsv = () => {
    if (!profileData) return;
    const rows = ["depth_m,steric_jepa_c,low_90_c,high_90_c,counterfactual_c"];
    profileData.continuous_profile.depths_m.forEach((z, i) => {
      const simT = simData ? simData.perturbed_temp_c[i] : "";
      rows.push(
        `${z},${profileData.continuous_profile.pred_temp_c[i]},${profileData.continuous_profile.low_90_c[i]},${profileData.continuous_profile.high_90_c[i]},${simT}`
      );
    });
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `steric_jepa_${profileData.lat}N_${profileData.lon}E_day${dayIdx}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const layerMeta = useMemo(
    () => LAYER_CATALOG.find((l) => l.id === layer) || LAYER_CATALOG[0],
    [layer]
  );

  // Initial metadata + health + held-out benchmark load
  useEffect(() => {
    Promise.all([
      fetch("/api/meta").then((r) => {
        if (!r.ok) throw new Error(`Meta HTTP ${r.status}`);
        return r.json();
      }),
      fetch("/api/benchmarks").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/health").then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([m, b, h]: [MetaResponse, BenchmarkResponse | null, HealthResponse | null]) => {
        setMeta(m);
        if (m.test_days.length > 0) setDayIdx(m.test_days[m.test_days.length - 1]);
        if (b) setBenchmarks(b);
        if (h) setHealth(h);
      })
      .catch((err) => setErrorMsg(`Backend connection pending: ${err.message}. Start uvicorn on port 8000.`));
  }, []);

  // Fetch 2D map slice on layer/day/depth change
  useEffect(() => {
    if (!meta) return;
    fetch(`/api/slice?day_idx=${dayIdx}&depth_idx=${depthIdx}&layer=${layer}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Slice HTTP ${r.status}`);
        return r.json();
      })
      .then((d: SliceResponse) => {
        setSliceData(d);
        setErrorMsg(null);
      })
      .catch((err) => setErrorMsg(err.message));
  }, [meta, dayIdx, depthIdx, layer]);

  // Fetch 1D continuous vertical profile on point/day change
  useEffect(() => {
    if (!meta) return;
    fetch(`/api/profile?day_idx=${dayIdx}&lat=${selectedLat}&lon=${selectedLon}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Profile HTTP ${r.status}`);
        return r.json();
      })
      .then((p: ProfileResponse) => setProfileData(p))
      .catch(() => {
        // Ignore transient land click
      });
  }, [meta, dayIdx, selectedLat, selectedLon]);

  // Fetch 2D vertical cross-section transect
  const transectCoord = transectAxis === "lat" ? selectedLat : selectedLon;
  useEffect(() => {
    if (!meta) return;
    fetch(`/api/transect?day_idx=${dayIdx}&axis=${transectAxis}&coord=${transectCoord}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Transect HTTP ${r.status}`);
        return r.json();
      })
      .then((t: TransectResponse) => setTransectData(t))
      .catch(() => {});
  }, [meta, dayIdx, transectAxis, transectCoord]);

  // Fetch Causal Counterfactual simulation when perturbations are non-zero
  useEffect(() => {
    if (!meta || (perturb.sst === 0 && perturb.sss === 0 && perturb.wind === 0)) {
      setSimData(null);
      setSimLoading(false);
      return;
    }
    const controller = new AbortController();
    setSimLoading(true);
    fetch(
      `/api/simulate?day_idx=${dayIdx}&lat=${selectedLat}&lon=${selectedLon}&delta_sst=${perturb.sst}&delta_sss=${perturb.sss}&delta_wind=${perturb.wind}`,
      { signal: controller.signal }
    )
      .then((r) => (r.ok ? r.json() : null))
      .then((s: SimulateResponse | null) => {
        if (s) setSimData(s);
        setSimLoading(false);
      })
      .catch(() => setSimLoading(false));
    return () => controller.abort();
  }, [meta, dayIdx, selectedLat, selectedLon, perturb]);

  return (
    <main className="app-shell">
      {/* Top Mission-Control Header */}
      <header className="top-bar">
        <div className="brand-title">
          <div
            style={{
              width: 38,
              height: 38,
              borderRadius: 10,
              background: "linear-gradient(135deg, #0284c7, #0d9488)",
              display: "grid",
              placeItems: "center",
            }}
          >
            <Waves size={20} color="#fff" />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <h1 style={{ fontSize: 18, fontWeight: 700, letterSpacing: "-0.01em" }}>
                OceanEmbed · STERIC-JEPA
              </h1>
              <span className="brand-badge">SIH26066 · INCOIS / MoES</span>
            </div>
            <p style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 2 }}>
              Steric-Disentangled Joint-Embedding Predictive Architecture · North Indian Ocean (5°N–30°N, 45°E–105°E ·
              0.25° Daily)
            </p>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 12 }}>
          <span className="status-dot" />
          <span className="mono" style={{ color: "var(--text-secondary)" }}>
            {meta
              ? `${health ? `${health.mode} (${health.data_source || meta.data_source || "nio"}) · ` : ""}${
                  meta.dates_iso?.[dayIdx] ? `${meta.dates_iso[dayIdx]} · ` : ""
                }Day ${dayIdx}/${meta.num_days - 1}`
              : "Connecting API & loading checkpoint..."}
          </span>
        </div>
      </header>

      {errorMsg && (
        <div
          style={{
            padding: "10px 14px",
            borderRadius: 10,
            background: "rgba(251, 113, 133, 0.14)",
            border: "1px solid rgba(251, 113, 133, 0.4)",
            color: "#fecdd3",
            fontSize: 13,
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Control Strip */}
      <section className="control-strip">
        <div className="control-group">
          <label className="control-label">
            <span>Physical / Latent Map Layer</span>
            <span>{layerMeta.unit}</span>
          </label>
          <select
            className="select-input"
            value={layer}
            onChange={(e) => setLayer(e.target.value as MapLayer)}
          >
            {LAYER_CATALOG.map((l) => (
              <option key={l.id} value={l.id}>
                {l.label} ({l.unit})
              </option>
            ))}
          </select>
          <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>{layerMeta.description}</span>
        </div>

        <div className="control-group">
          <label className="control-label">
            <span>Target Depth Level</span>
            <span className="mono" style={{ color: "var(--accent-cyan)" }}>
              {meta ? `${meta.depths_m[depthIdx]} m` : "50 m"}
            </span>
          </label>
          <input
            type="range"
            min={0}
            max={meta ? meta.depths_m.length - 1 : 14}
            value={depthIdx}
            disabled={!layerMeta.hasDepth}
            onChange={(e) => setDepthIdx(Number(e.target.value))}
          />
          <div className="pill-row">
            {[0, 3, 5, 7, 10, 14].map((di) => (
              <button
                key={di}
                type="button"
                disabled={!layerMeta.hasDepth}
                className={`pill-btn ${depthIdx === di && layerMeta.hasDepth ? "active" : ""}`}
                onClick={() => setDepthIdx(di)}
              >
                {meta ? `${meta.depths_m[di]}m` : `${di}`}
              </button>
            ))}
          </div>
        </div>

        <div className="control-group">
          <label className="control-label">
            <span>Timeline Day (Chronological Split)</span>
            <span className="mono" style={{ color: "var(--accent-teal)" }}>
              {meta?.dates_iso?.[dayIdx] ? `${meta.dates_iso[dayIdx]} · ` : ""}Day {dayIdx}{" "}
              {meta?.test_days.includes(dayIdx) ? "(Blind Test)" : "(Train/Val)"}
            </span>
          </label>
          <input
            type="range"
            min={0}
            max={meta ? meta.num_days - 1 : 29}
            value={dayIdx}
            onChange={(e) => setDayIdx(Number(e.target.value))}
          />
          <div className="control-label" style={{ marginTop: 2 }}>
            <span>Oceanographic Landmark Preset</span>
          </div>
          <select
            className="select-input"
            value={`${selectedLat},${selectedLon}`}
            onChange={(e) => {
              const [la, lo] = e.target.value.split(",").map(Number);
              setSelectedLat(la);
              setSelectedLon(lo);
            }}
          >
            {PRESET_POINTS.map((p) => (
              <option key={p.label} value={`${p.lat},${p.lon}`}>
                {p.label}
              </option>
            ))}
          </select>
        </div>
      </section>

      {/* Main Spatial + Vertical Profile Grid */}
      <section className="main-grid">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <Compass size={16} color="#38bdf8" />
              North Indian Ocean Basin Field · {layerMeta.label}
              {layerMeta.hasDepth && meta ? ` @ ${meta.depths_m[depthIdx]} m` : ""}
            </div>
            <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
              Click ocean cell to probe water column
            </span>
          </div>

          {meta && sliceData ? (
            <OceanHeatmapCanvas
              lats={meta.lats}
              lons={meta.lons}
              grid={sliceData.grid}
              vmin={sliceData.vmin}
              vmax={sliceData.vmax}
              layerMeta={layerMeta}
              selectedLat={selectedLat}
              selectedLon={selectedLon}
              argoMarkers={sliceData.argo_markers}
              transectAxis={transectAxis}
              transectCoord={transectCoord}
              onSelectPoint={(la, lo) => {
                setSelectedLat(la);
                setSelectedLon(lo);
              }}
            />
          ) : (
            <div style={{ padding: 60, textAlign: "center", color: "var(--text-muted)" }}>
              Loading North Indian Ocean tensor field...
            </div>
          )}
        </div>

        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <Activity size={16} color="#2dd4bf" />
              Continuous Water-Column Profile vs. Argo & GLORYS12
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="mono" style={{ fontSize: 11.5, color: "var(--accent-cyan)" }}>
                {selectedLat.toFixed(2)}°N, {selectedLon.toFixed(2)}°E
              </span>
              {profileData && (
                <button
                  type="button"
                  className="pill-btn"
                  onClick={exportProfileCsv}
                  style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                  title="Download 50-point continuous profile CSV"
                >
                  <Download size={12} /> CSV
                </button>
              )}
            </div>
          </div>

          {profileData ? (
            <VerticalProfileChart profile={profileData} simulation={simData} />
          ) : (
            <div style={{ padding: 60, textAlign: "center", color: "var(--text-muted)" }}>
              Select an ocean coordinate...
            </div>
          )}
        </div>
      </section>

      <CounterfactualPanel
        deltaSst={perturb.sst}
        deltaSss={perturb.sss}
        deltaWind={perturb.wind}
        onChange={setPerturb}
        simulation={simData}
        loading={simLoading}
      />

      {/* Secondary Row: Vertical Ocean Transect + INCOIS Diagnostics / Benchmarks */}
      <section className="secondary-grid">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <Layers size={16} color="#fbbf24" />
              Vertical Ocean Cross-Section ({transectAxis === "lat" ? `Zonal @ ${selectedLat}°N` : `Meridional @ ${selectedLon}°E`})
            </div>

            <div className="pill-row">
              <button
                type="button"
                className={`pill-btn ${transectAxis === "lat" ? "active" : ""}`}
                onClick={() => setTransectAxis("lat")}
              >
                Zonal (AS ↔ BoB)
              </button>
              <button
                type="button"
                className={`pill-btn ${transectAxis === "lon" ? "active" : ""}`}
                onClick={() => setTransectAxis("lon")}
              >
                Meridional (N ↔ S)
              </button>
              <select
                className="select-input"
                style={{ padding: "4px 8px", fontSize: 12 }}
                value={transectMetric}
                onChange={(e) => setTransectMetric(e.target.value as "temp" | "argo_delta" | "uncertainty")}
              >
                <option value="temp">Temperature (°C)</option>
                <option value="argo_delta">Argo Debias ΔT (°C)</option>
                <option value="uncertainty">90% Uncertainty (±°C)</option>
              </select>
            </div>
          </div>

          {transectData ? (
            <TransectCanvas transect={transectData} metric={transectMetric} />
          ) : (
            <div style={{ padding: 48, textAlign: "center", color: "var(--text-muted)" }}>
              Computing ocean cross-section...
            </div>
          )}
        </div>

        <DiagnosticsPanel profile={profileData} benchmarks={benchmarks} />
      </section>
    </main>
  );
}
