"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { sampleColormap } from "@/lib/colormaps";
import type { TransectResponse } from "@/lib/types";

interface TransectCanvasProps {
  transect: TransectResponse;
  metric: "temp" | "argo_delta" | "uncertainty";
}

export default function TransectCanvas({ transect, metric }: TransectCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverPt, setHoverPt] = useState<{ coord: number; depth: number; val: number | null } | null>(null);

  const matrix = useMemo(() => {
    if (metric === "argo_delta") return transect.argo_delta_matrix;
    if (metric === "uncertainty") return transect.uncertainty_matrix;
    return transect.temp_matrix;
  }, [transect, metric]);

  const { vmin, vmax, cmap, unit } = useMemo(() => {
    const flat = matrix.flat().filter((v): v is number => v !== null && Number.isFinite(v));
    if (flat.length === 0) return { vmin: 0, vmax: 1, cmap: "thermal" as const, unit: "°C" };
    const lo = Math.min(...flat);
    const hi = Math.max(...flat);
    if (metric === "argo_delta") {
      const m = Math.max(Math.abs(lo), Math.abs(hi), 0.1);
      return { vmin: -m, vmax: m, cmap: "diverging" as const, unit: "°C" };
    }
    if (metric === "uncertainty") {
      return { vmin: lo, vmax: Math.max(hi, lo + 0.05), cmap: "plasma" as const, unit: "±°C" };
    }
    return { vmin: lo, vmax: Math.max(hi, lo + 1), cmap: "thermal" as const, unit: "°C" };
  }, [matrix, metric]);

  const nZ = transect.depths_m.length;
  const nX = transect.coords.length;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || nZ === 0 || nX === 0 || matrix.length !== nZ) return;
    canvas.width = nX;
    canvas.height = nZ;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(nX, nZ);
    const data = img.data;
    const span = Math.max(vmax - vmin, 1e-4);

    for (let zi = 0; zi < nZ; zi++) {
      const row = matrix[zi];
      for (let xi = 0; xi < nX; xi++) {
        const val = row[xi];
        const off = (zi * nX + xi) * 4;
        if (val === null || !Number.isFinite(val)) {
          data[off] = 17;
          data[off + 1] = 24;
          data[off + 2] = 39;
          data[off + 3] = 255;
        } else {
          const [r, g, b] = sampleColormap(cmap, (val - vmin) / span);
          data[off] = r;
          data[off + 1] = g;
          data[off + 2] = b;
          data[off + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [matrix, nZ, nX, vmin, vmax, cmap]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
          const xi = Math.round(rx * (nX - 1));
          const zi = Math.round(ry * (nZ - 1));
          setHoverPt({
            coord: transect.coords[xi],
            depth: transect.depths_m[zi],
            val: matrix[zi]?.[xi] ?? null,
          });
        }}
        onMouseLeave={() => setHoverPt(null)}
        style={{
          position: "relative",
          width: "100%",
          height: 225,
          borderRadius: 10,
          overflow: "hidden",
          border: "1px solid var(--border-subtle)",
          background: "#0b1220",
        }}
      >
        <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} />

        {/* Depth & Coordinate Axis Hints */}
        <div
          className="mono"
          style={{
            position: "absolute",
            left: 8,
            top: 6,
            fontSize: 10.5,
            background: "rgba(5,11,22,0.72)",
            padding: "2px 6px",
            borderRadius: 5,
            color: "#cbd5e1",
          }}
        >
          0 m (Surface)
        </div>
        <div
          className="mono"
          style={{
            position: "absolute",
            left: 8,
            top: "46%",
            fontSize: 10.5,
            background: "rgba(5,11,22,0.72)",
            padding: "2px 6px",
            borderRadius: 5,
            color: "#cbd5e1",
          }}
        >
          ~100 m (Thermocline)
        </div>
        <div
          className="mono"
          style={{
            position: "absolute",
            left: 8,
            bottom: 6,
            fontSize: 10.5,
            background: "rgba(5,11,22,0.72)",
            padding: "2px 6px",
            borderRadius: 5,
            color: "#cbd5e1",
          }}
        >
          1000 m (Mesopelagic)
        </div>

        {hoverPt && (
          <div
            className="mono"
            style={{
              position: "absolute",
              right: 8,
              bottom: 6,
              fontSize: 11,
              background: "rgba(5,11,22,0.85)",
              border: "1px solid var(--border-subtle)",
              padding: "3px 8px",
              borderRadius: 6,
              color: "#f8fafc",
            }}
          >
            {transect.axis === "lat" ? `${hoverPt.coord.toFixed(2)}°E` : `${hoverPt.coord.toFixed(2)}°N`} ·{" "}
            {hoverPt.depth} m · {hoverPt.val === null ? "Land" : `${hoverPt.val.toFixed(3)} ${unit}`}
          </div>
        )}
      </div>
      <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-secondary)" }}>
        <span>
          {transect.axis === "lat" ? `${transect.coords[0]}°E` : `${transect.coords[0]}°N`}
        </span>
        <span>
          Range: [{vmin.toFixed(2)}, {vmax.toFixed(2)}] {unit} (non-linear 15-level vertical scale)
        </span>
        <span>
          {transect.axis === "lat" ? `${transect.coords[nX - 1]}°E` : `${transect.coords[nX - 1]}°N`}
        </span>
      </div>
    </div>
  );
}
