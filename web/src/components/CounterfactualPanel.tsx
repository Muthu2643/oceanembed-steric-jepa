"use client";

import React from "react";
import { Flame, RotateCcw } from "lucide-react";
import type { SimulateResponse } from "@/lib/types";

interface CounterfactualPanelProps {
  deltaSst: number;
  deltaSss: number;
  deltaWind: number;
  onChange: (next: { sst: number; sss: number; wind: number }) => void;
  simulation: SimulateResponse | null;
  loading: boolean;
}

const fmtSigned = (v: number, digits = 2) => `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;

export default function CounterfactualPanel({
  deltaSst,
  deltaSss,
  deltaWind,
  onChange,
  simulation,
  loading,
}: CounterfactualPanelProps) {
  const isActive = deltaSst !== 0 || deltaSss !== 0 || deltaWind !== 0;

  return (
    <div className="panel">
      <div className="panel-header">
        <div className="panel-title">
          <Flame size={16} color="#fb7185" />
          Causal Steric Counterfactual Lab (Surface Forcing → 1000 m Response)
        </div>
        <button
          type="button"
          className="pill-btn"
          onClick={() => onChange({ sst: 0, sss: 0, wind: 0 })}
          style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
        >
          <RotateCcw size={12} /> Reset
        </button>
      </div>

      {/* Presets */}
      <div className="pill-row" style={{ marginBottom: 12 }}>
        <button
          type="button"
          className="pill-btn"
          onClick={() => onChange({ sst: -1.8, sss: -0.4, wind: 16.0 })}
        >
          Tropical Cyclone Wake
        </button>
        <button
          type="button"
          className="pill-btn"
          onClick={() => onChange({ sst: 0.4, sss: -2.4, wind: -2.0 })}
        >
          BoB Freshwater Plume
        </button>
        <button
          type="button"
          className="pill-btn"
          onClick={() => onChange({ sst: -1.2, sss: 0.6, wind: 12.0 })}
        >
          Somali Upwelling Surge
        </button>
      </div>

      {/* Sliders */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))",
          gap: 12,
          marginBottom: 12,
        }}
      >
        <div className="control-group">
          <label className="control-label">
            <span>ΔSST Perturbation</span>
            <span className="mono" style={{ color: "#fbbf24" }}>
              {fmtSigned(deltaSst, 1)} °C
            </span>
          </label>
          <input
            type="range"
            min={-4}
            max={4}
            step={0.2}
            value={deltaSst}
            onChange={(e) => onChange({ sst: Number(e.target.value), sss: deltaSss, wind: deltaWind })}
          />
        </div>

        <div className="control-group">
          <label className="control-label">
            <span>ΔSSS Salinity Plume</span>
            <span className="mono" style={{ color: "#2dd4bf" }}>
              {fmtSigned(deltaSss, 1)} PSU
            </span>
          </label>
          <input
            type="range"
            min={-4}
            max={4}
            step={0.2}
            value={deltaSss}
            onChange={(e) => onChange({ sst: deltaSst, sss: Number(e.target.value), wind: deltaWind })}
          />
        </div>

        <div className="control-group">
          <label className="control-label">
            <span>ΔWind Mixing Burst</span>
            <span className="mono" style={{ color: "#38bdf8" }}>
              {fmtSigned(deltaWind, 1)} m/s
            </span>
          </label>
          <input
            type="range"
            min={-15}
            max={25}
            step={1}
            value={deltaWind}
            onChange={(e) => onChange({ sst: deltaSst, sss: deltaSss, wind: Number(e.target.value) })}
          />
        </div>
      </div>

      {/* Response Summary */}
      {isActive && simulation ? (
        <div
          style={{
            padding: "10px 12px",
            borderRadius: 8,
            background: "rgba(251, 113, 133, 0.08)",
            border: "1px solid rgba(251, 113, 133, 0.28)",
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            gap: 10,
            fontSize: 12,
          }}
        >
          <span className="mono" style={{ color: "#fecdd3" }}>
            ΔTCHP: <strong>{fmtSigned(simulation.deltas.tchp_kj_cm2, 1)} kJ/cm²</strong> · ΔD20:{" "}
            <strong>{fmtSigned(simulation.deltas.d20_m, 1)} m</strong> · ΔInversion:{" "}
            <strong>{fmtSigned(simulation.deltas.bob_inversion_c, 2)} °C</strong> · ΔBarrier:{" "}
            <strong>{fmtSigned(simulation.deltas.barrier_prob * 100, 1)}%</strong>
          </span>
          <span className="mono" style={{ color: "var(--text-secondary)" }}>
            Latent shift: Δz_thermo {fmtSigned(simulation.latent_delta.thermo, 3)} · Δz_halo{" "}
            {fmtSigned(simulation.latent_delta.halo, 3)} · Δz_ekman{" "}
            {fmtSigned(simulation.latent_delta.ekman, 3)}
          </span>
        </div>
      ) : (
        <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
          {loading
            ? "Propagating surface anomaly through JEPA causal predictor..."
            : "Adjust ΔSST, ΔSSS, or ΔWind (or pick a cyclone/plume preset) to overlay causal 0–1000 m steric response."}
        </div>
      )}
    </div>
  );
}
