"use client";

import React from "react";
import type { BenchmarkResponse, ProfileResponse } from "@/lib/types";

interface DiagnosticsPanelProps {
  profile: ProfileResponse | null;
  benchmarks: BenchmarkResponse | null;
}

export default function DiagnosticsPanel({ profile, benchmarks }: DiagnosticsPanelProps) {
  const energyTotal = profile
    ? Math.max(profile.latent_energy.thermo + profile.latent_energy.halo + profile.latent_energy.ekman, 1e-4)
    : 1;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Operational Hazard & Steric Disentanglement KPIs */}
      {profile && (
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              INCOIS Operational Indices & Steric Latent Decomposition
            </div>
            <span className="mono" style={{ fontSize: 12, color: "var(--accent-teal)" }}>
              {profile.subbasin} · {profile.lat}°N, {profile.lon}°E
            </span>
          </div>

          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Cyclone Heat (TCHP)</div>
              <div className="kpi-value" style={{ color: "var(--accent-amber)" }}>
                {profile.diagnostics.tchp_kj_cm2} <span style={{ fontSize: 12 }}>kJ/cm²</span>
              </div>
              <div className="kpi-sub">Integrated &gt;26°C fuel</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">D20 Thermocline</div>
              <div className="kpi-value" style={{ color: "var(--accent-cyan)" }}>
                {profile.diagnostics.d20_m} <span style={{ fontSize: 12 }}>m</span>
              </div>
              <div className="kpi-sub">MLD: {profile.diagnostics.mld_m} m</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">BoB Inversion / Barrier</div>
              <div
                className="kpi-value"
                style={{
                  color: profile.diagnostics.bob_inversion_c > 0.15 ? "var(--accent-rose)" : "var(--accent-teal)",
                }}
              >
                +{profile.diagnostics.bob_inversion_c}°C
              </div>
              <div className="kpi-sub">
                Barrier prob: {(profile.diagnostics.barrier_prob * 100).toFixed(0)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Steric Split (η_T / η_H)</div>
              <div className="kpi-value" style={{ fontSize: 15 }}>
                {profile.diagnostics.eta_thermo >= 0 ? "+" : ""}
                {profile.diagnostics.eta_thermo} / {profile.diagnostics.eta_halo >= 0 ? "+" : ""}
                {profile.diagnostics.eta_halo} m
              </div>
              <div className="kpi-sub">
                SST {profile.surface.sst_c}°C · SSS {profile.surface.sss_psu ?? "–"} PSU
              </div>
            </div>
          </div>

          {/* Orthogonal Steric Subspace Bar */}
          <div style={{ marginTop: 14 }}>
            <div className="control-label" style={{ marginBottom: 6 }}>
              <span>Disentangled Embedding Energy Allocation</span>
              <span className="mono">
                z_thermo ({profile.latent_energy.thermo}) · z_halo ({profile.latent_energy.halo}) · z_ekman (
                {profile.latent_energy.ekman})
              </span>
            </div>
            <div
              style={{
                display: "flex",
                height: 11,
                borderRadius: 999,
                overflow: "hidden",
                background: "#0f1d36",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div
                style={{
                  width: `${(profile.latent_energy.thermo / energyTotal) * 100}%`,
                  background: "#f59e0b",
                }}
                title="Thermosteric Subspace"
              />
              <div
                style={{
                  width: `${(profile.latent_energy.halo / energyTotal) * 100}%`,
                  background: "#2dd4bf",
                }}
                title="Halosteric / Barrier-Layer Subspace"
              />
              <div
                style={{
                  width: `${(profile.latent_energy.ekman / energyTotal) * 100}%`,
                  background: "#38bdf8",
                }}
                title="Ekman Wind-Mixing Subspace"
              />
            </div>
          </div>
        </div>
      )}

      {/* Held-Out Argo Validation Table + Depth-Band Comparison */}
      {benchmarks && (
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">Held-Out Independent Argo Validation</div>
            <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
              {benchmarks.n_test_casts} casts · {benchmarks.n_obs_points} raw depth pts
            </span>
          </div>

          {benchmarks.kaggle_t4_metrics && (
            <div
              style={{
                marginBottom: 12,
                padding: "8px 12px",
                borderRadius: 8,
                background: "rgba(56, 189, 248, 0.09)",
                border: "1px solid rgba(56, 189, 248, 0.25)",
                display: "flex",
                justifyContent: "space-between",
                flexWrap: "wrap",
                gap: 8,
                fontSize: 12,
              }}
            >
              <span style={{ color: "#bae6fd", fontWeight: 600 }}>
                Hugging Face GPU Checkpoint ({benchmarks.kaggle_t4_metrics.device?.toUpperCase() || "CUDA"}
                {benchmarks.kaggle_t4_metrics.data_source ? ` · ${benchmarks.kaggle_t4_metrics.data_source}` : ""})
              </span>
              <span className="mono" style={{ color: "#e0f2fe" }}>
                RMSE {benchmarks.kaggle_t4_metrics.rmse.toFixed(3)}°C · r={benchmarks.kaggle_t4_metrics.r.toFixed(4)}
                {benchmarks.kaggle_t4_metrics.picp_90 !== undefined
                  ? ` · PICP90 ${(benchmarks.kaggle_t4_metrics.picp_90 * 100).toFixed(1)}%`
                  : ""}
                {benchmarks.kaggle_t4_metrics.crps !== undefined
                  ? ` · CRPS ${benchmarks.kaggle_t4_metrics.crps.toFixed(3)}`
                  : ""}
              </span>
            </div>
          )}

          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>RMSE (°C)</th>
                  <th>Bias (°C)</th>
                  <th>r</th>
                  <th>BoB RMSE</th>
                  <th>CRPS / PICP90</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.models.map((m) => (
                  <tr key={m.name} className={m.name.includes("Full") ? "highlight-row" : undefined}>
                    <td style={{ fontWeight: m.name.includes("Full") ? 650 : 450 }}>{m.name}</td>
                    <td className="mono">{m.rmse.toFixed(3)}</td>
                    <td className="mono">{m.bias >= 0 ? `+${m.bias.toFixed(3)}` : m.bias.toFixed(3)}</td>
                    <td className="mono">{m.r.toFixed(4)}</td>
                    <td className="mono">{m.bob_rmse !== undefined ? m.bob_rmse.toFixed(3) : "—"}</td>
                    <td className="mono">
                      {m.crps !== undefined ? `${m.crps.toFixed(3)} / ${(m.picp_90! * 100).toFixed(1)}%` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Depth-Band RMSE Bars */}
          <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="control-label">
              <span>Depth-Resolved Argo RMSE Comparison (0–1000 m)</span>
              <span>Climatology vs GLORYS vs STERIC-JEPA Full</span>
            </div>
            {benchmarks.depth_bands.map((b) => {
              const maxR = Math.max(b.climatology_rmse, b.glorys_rmse, b.steric_full_rmse, 0.4);
              return (
                <div key={b.band} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                    <span style={{ color: "var(--text-secondary)" }}>{b.band}</span>
                    <span className="mono" style={{ fontSize: 11 }}>
                      Clim {b.climatology_rmse} · GLORYS {b.glorys_rmse} ·{" "}
                      <strong style={{ color: "#38bdf8" }}>STERIC {b.steric_full_rmse}°C</strong>
                    </span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
                    <div style={{ height: 5, background: "#1e293b", borderRadius: 4 }}>
                      <div
                        style={{
                          width: `${(b.climatology_rmse / maxR) * 100}%`,
                          height: "100%",
                          background: "#64748b",
                          borderRadius: 4,
                        }}
                      />
                    </div>
                    <div style={{ height: 5, background: "#1e293b", borderRadius: 4 }}>
                      <div
                        style={{
                          width: `${(b.glorys_rmse / maxR) * 100}%`,
                          height: "100%",
                          background: "#f59e0b",
                          borderRadius: 4,
                        }}
                      />
                    </div>
                    <div style={{ height: 5, background: "#1e293b", borderRadius: 4 }}>
                      <div
                        style={{
                          width: `${(b.steric_full_rmse / maxR) * 100}%`,
                          height: "100%",
                          background: "#38bdf8",
                          borderRadius: 4,
                        }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
