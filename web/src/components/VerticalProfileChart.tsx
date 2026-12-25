"use client";

import React from "react";
import type { ProfileResponse, SimulateResponse } from "@/lib/types";

interface VerticalProfileChartProps {
  profile: ProfileResponse;
  simulation?: SimulateResponse | null;
}

export default function VerticalProfileChart({ profile, simulation }: VerticalProfileChartProps) {
  const width = 540;
  const height = 370;
  const pad = { top: 20, right: 20, bottom: 42, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const cont = profile.continuous_profile;
  const allTemps = [
    ...cont.low_90_c,
    ...cont.high_90_c,
    ...profile.glorys_temp_c,
    ...profile.clim_temp_c,
    ...(simulation ? simulation.perturbed_temp_c : []),
    ...(profile.nearest_argo ? profile.nearest_argo.temps_c : []),
  ].filter((v) => Number.isFinite(v));

  const tMin = Math.floor(Math.min(...allTemps, 4) - 1);
  const tMax = Math.ceil(Math.max(...allTemps, 30) + 1);

  const toX = (t: number) => pad.left + ((t - tMin) / Math.max(tMax - tMin, 1)) * plotW;
  // Slightly emphasize upper 0-250 m thermocline/barrier layer via square-root depth scaling
  const toY = (z: number) => pad.top + (Math.sqrt(Math.max(0, z)) / Math.sqrt(1000)) * plotH;

  const linePath = (zs: number[], ts: number[]) =>
    zs
      .map((z, i) => `${i === 0 ? "M" : "L"} ${toX(ts[i]).toFixed(1)} ${toY(z).toFixed(1)}`)
      .join(" ");

  const bandPolygon = () => {
    const upper = cont.depths_m.map((z, i) => `${toX(cont.high_90_c[i]).toFixed(1)},${toY(z).toFixed(1)}`);
    const lower = [...cont.depths_m]
      .reverse()
      .map((z, i) => {
        const revIdx = cont.depths_m.length - 1 - i;
        return `${toX(cont.low_90_c[revIdx]).toFixed(1)},${toY(z).toFixed(1)}`;
      });
    return [...upper, ...lower].join(" ");
  };

  const depthTicks = [0, 20, 50, 100, 200, 500, 1000];
  const tempTicks = Array.from({ length: 6 }, (_, i) => tMin + ((tMax - tMin) * i) / 5);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: "100%",
          height: "auto",
          background: "#071020",
          borderRadius: 10,
          border: "1px solid var(--border-subtle)",
        }}
      >
        {/* Grid lines */}
        {depthTicks.map((z) => (
          <g key={`z-${z}`}>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={toY(z)}
              y2={toY(z)}
              stroke="rgba(148,163,184,0.16)"
              strokeDasharray="3 3"
            />
            <text
              x={pad.left - 8}
              y={toY(z) + 4}
              textAnchor="end"
              fill="#9bb3cf"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
            >
              {z}m
            </text>
          </g>
        ))}

        {tempTicks.map((t, idx) => (
          <g key={`t-${idx}`}>
            <line
              y1={pad.top}
              y2={height - pad.bottom}
              x1={toX(t)}
              x2={toX(t)}
              stroke="rgba(148,163,184,0.12)"
            />
            <text
              x={toX(t)}
              y={height - pad.bottom + 16}
              textAnchor="middle"
              fill="#9bb3cf"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
            >
              {t.toFixed(0)}°C
            </text>
          </g>
        ))}

        {/* D20 & 26C reference lines */}
        {26 >= tMin && 26 <= tMax && (
          <line
            x1={toX(26)}
            x2={toX(26)}
            y1={pad.top}
            y2={height - pad.bottom}
            stroke="rgba(245, 158, 11, 0.35)"
            strokeDasharray="4 4"
          />
        )}

        {/* 90% Conformal Uncertainty Shaded Band */}
        <polygon points={bandPolygon()} fill="rgba(56, 189, 248, 0.18)" />

        {/* Climatology Dotted Line */}
        <path
          d={linePath(profile.depths_m, profile.clim_temp_c)}
          fill="none"
          stroke="#64748b"
          strokeWidth={1.6}
          strokeDasharray="2.5 3.5"
        />

        {/* GLORYS12 Dashed Line */}
        <path
          d={linePath(profile.depths_m, profile.glorys_temp_c)}
          fill="none"
          stroke="#f59e0b"
          strokeWidth={1.8}
          strokeDasharray="6 4"
        />

        {/* Continuous STERIC-JEPA 50-Point Line */}
        <path d={linePath(cont.depths_m, cont.pred_temp_c)} fill="none" stroke="#38bdf8" strokeWidth={2.6} />

        {/* Causal Counterfactual Perturbed Profile */}
        {simulation && (
          <path
            d={linePath(simulation.depths_m, simulation.perturbed_temp_c)}
            fill="none"
            stroke="#fb7185"
            strokeWidth={2.4}
            strokeDasharray="5 3"
          />
        )}

        {/* Nearest Real Argo Float Observations */}
        {profile.nearest_argo &&
          profile.nearest_argo.depths_m.map((z, i) => (
            <polygon
              key={`argo-${i}`}
              points={`${toX(profile.nearest_argo!.temps_c[i])},${toY(z) - 4.2} ${
                toX(profile.nearest_argo!.temps_c[i]) + 4.2
              },${toY(z)} ${toX(profile.nearest_argo!.temps_c[i])},${toY(z) + 4.2} ${
                toX(profile.nearest_argo!.temps_c[i]) - 4.2
              },${toY(z)}`}
              fill="#2dd4bf"
              stroke="#042f2e"
              strokeWidth={1}
            />
          ))}

        {/* Axis Titles */}
        <text x={width / 2} y={height - 6} textAnchor="middle" fill="#9bb3cf" fontSize="11">
          Subsurface Ocean Temperature (°C) — √Depth Scale Highlighting 0–200 m
        </text>
      </svg>

      {/* Legend */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 14, fontSize: 11.5, color: "var(--text-secondary)" }}>
        <span>
          <span style={{ color: "#38bdf8", fontWeight: 700 }}>━━</span> STERIC-JEPA (50-pt Continuous)
        </span>
        {simulation && (
          <span>
            <span style={{ color: "#fb7185", fontWeight: 700 }}>╍╍</span> Counterfactual Perturbed
          </span>
        )}
        <span>
          <span style={{ color: "rgba(56,189,248,0.65)", fontWeight: 700 }}>██</span> 90% Conformal Band
        </span>
        <span>
          <span style={{ color: "#f59e0b", fontWeight: 700 }}>╌╌</span> GLORYS12 Reanalysis
        </span>
        <span>
          <span style={{ color: "#64748b", fontWeight: 700 }}>┈</span> Climatology
        </span>
        {profile.nearest_argo && (
          <span>
            <span style={{ color: "#2dd4bf", fontWeight: 700 }}>◆</span> Nearest Argo ({profile.nearest_argo.lat}°N,{" "}
            {profile.nearest_argo.lon}°E, Δ={profile.nearest_argo.distance_deg}°)
          </span>
        )}
      </div>
    </div>
  );
}
