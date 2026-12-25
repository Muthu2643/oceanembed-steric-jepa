"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { cssGradient, sampleColormap } from "@/lib/colormaps";
import type { ArgoMarker, LayerMeta } from "@/lib/types";

interface OceanHeatmapCanvasProps {
  lats: number[];
  lons: number[];
  grid: (number | null)[][];
  vmin: number;
  vmax: number;
  layerMeta: LayerMeta;
  selectedLat: number;
  selectedLon: number;
  argoMarkers: ArgoMarker[];
  transectAxis: "lat" | "lon";
  transectCoord: number;
  onSelectPoint: (lat: number, lon: number) => void;
}

export default function OceanHeatmapCanvas({
  lats,
  lons,
  grid,
  vmin,
  vmax,
  layerMeta,
  selectedLat,
  selectedLon,
  argoMarkers,
  transectAxis,
  transectCoord,
  onSelectPoint,
}: OceanHeatmapCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ lat: number; lon: number; val: number | null } | null>(null);

  const nLat = lats.length;
  const nLon = lons.length;

  // Diverging colormaps center around 0 when span crosses zero
  const [cMin, cMax] = useMemo(() => {
    if (layerMeta.colormap === "diverging" && vmin < 0 && vmax > 0) {
      const m = Math.max(Math.abs(vmin), Math.abs(vmax), 1e-3);
      return [-m, m];
    }
    return [vmin, Math.max(vmax, vmin + 1e-4)];
  }, [layerMeta.colormap, vmin, vmax]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || nLat === 0 || nLon === 0 || grid.length !== nLat) return;
    canvas.width = nLon;
    canvas.height = nLat;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(nLon, nLat);
    const data = img.data;
    const span = cMax - cMin;

    for (let iy = 0; iy < nLat; iy++) {
      // Flip vertically so northernmost latitude (30 N) sits at top row
      const srcRow = grid[nLat - 1 - iy];
      for (let ix = 0; ix < nLon; ix++) {
        const val = srcRow[ix];
        const off = (iy * nLon + ix) * 4;
        if (val === null || !Number.isFinite(val)) {
          // Crisp dark continental landmass color
          data[off] = 17;
          data[off + 1] = 24;
          data[off + 2] = 39;
          data[off + 3] = 255;
        } else {
          const norm = (val - cMin) / span;
          const [r, g, b] = sampleColormap(layerMeta.colormap, norm);
          data[off] = r;
          data[off + 1] = g;
          data[off + 2] = b;
          data[off + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [grid, nLat, nLon, cMin, cMax, layerMeta.colormap]);

  const toPctX = (lon: number) => ((lon - lons[0]) / Math.max(lons[nLon - 1] - lons[0], 1e-4)) * 100;
  const toPctY = (lat: number) => ((lats[nLat - 1] - lat) / Math.max(lats[nLat - 1] - lats[0], 1e-4)) * 100;

  const eventToGrid = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const ix = Math.round(rx * (nLon - 1));
    const iyFromTop = Math.round(ry * (nLat - 1));
    const iy = nLat - 1 - iyFromTop;
    return {
      lat: lats[iy],
      lon: lons[ix],
      val: grid[iy]?.[ix] ?? null,
    };
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div
        onMouseMove={(e) => setHoverInfo(eventToGrid(e))}
        onMouseLeave={() => setHoverInfo(null)}
        onClick={(e) => {
          const pt = eventToGrid(e);
          if (pt.val !== null) onSelectPoint(pt.lat, pt.lon);
        }}
        style={{
          position: "relative",
          width: "100%",
          aspectRatio: `${nLon} / ${nLat}`,
          borderRadius: 10,
          overflow: "hidden",
          border: "1px solid var(--border-subtle)",
          cursor: "crosshair",
          background: "#0b1220",
        }}
      >
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", display: "block", imageRendering: "auto" }}
        />

        {/* SVG coordinate gridlines, transect cut, Argo floats, and active cursor */}
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
        >
          {/* Lat/Lon subtle graticule */}
          {[10, 15, 20, 25].map((latTick) => {
            const y = toPctY(latTick);
            return (
              <line
                key={`lat-${latTick}`}
                x1={0}
                x2={100}
                y1={y}
                y2={y}
                stroke="rgba(255,255,255,0.12)"
                strokeWidth={0.22}
                strokeDasharray="1 1"
              />
            );
          })}
          {[55, 65, 75, 85, 95].map((lonTick) => {
            const x = toPctX(lonTick);
            return (
              <line
                key={`lon-${lonTick}`}
                y1={0}
                y2={100}
                x1={x}
                x2={x}
                stroke="rgba(255,255,255,0.12)"
                strokeWidth={0.22}
                strokeDasharray="1 1"
              />
            );
          })}

          {/* Active Transect Cut Line */}
          {transectAxis === "lat" ? (
            <line
              x1={0}
              x2={100}
              y1={toPctY(transectCoord)}
              y2={toPctY(transectCoord)}
              stroke="#fbbf24"
              strokeWidth={0.45}
              strokeDasharray="1.8 1"
            />
          ) : (
            <line
              y1={0}
              y2={100}
              x1={toPctX(transectCoord)}
              x2={toPctX(transectCoord)}
              stroke="#fbbf24"
              strokeWidth={0.45}
              strokeDasharray="1.8 1"
            />
          )}

          {/* Argo float markers */}
          {argoMarkers.map((m, idx) => {
            const cx = toPctX(m.lon);
            const cy = toPctY(m.lat);
            return (
              <circle
                key={`${m.lat}-${m.lon}-${idx}`}
                cx={cx}
                cy={cy}
                r={0.9}
                fill="#2dd4bf"
                stroke="#042f2e"
                strokeWidth={0.35}
                opacity={0.92}
              />
            );
          })}

          {/* Selected Coordinate Crosshair */}
          <circle
            cx={toPctX(selectedLon)}
            cy={toPctY(selectedLat)}
            r={1.7}
            fill="none"
            stroke="#ffffff"
            strokeWidth={0.55}
          />
          <circle cx={toPctX(selectedLon)} cy={toPctY(selectedLat)} r={0.55} fill="#38bdf8" />
        </svg>

        {/* Sub-basin labels & hover readout */}
        <div
          style={{
            position: "absolute",
            left: 10,
            top: 8,
            fontSize: 11,
            color: "rgba(226, 238, 255, 0.86)",
            background: "rgba(5, 11, 22, 0.65)",
            padding: "3px 8px",
            borderRadius: 6,
          }}
        >
          Arabian Sea · 15°N, 64°E
        </div>
        <div
          style={{
            position: "absolute",
            right: 10,
            top: 8,
            fontSize: 11,
            color: "rgba(226, 238, 255, 0.86)",
            background: "rgba(5, 11, 22, 0.65)",
            padding: "3px 8px",
            borderRadius: 6,
          }}
        >
          Bay of Bengal · 15°N, 88°E
        </div>

        {hoverInfo && (
          <div
            className="mono"
            style={{
              position: "absolute",
              left: 10,
              bottom: 8,
              fontSize: 11.5,
              background: "rgba(5, 11, 22, 0.84)",
              border: "1px solid var(--border-subtle)",
              padding: "4px 9px",
              borderRadius: 6,
              color: "#e2f1ff",
            }}
          >
            {hoverInfo.lat.toFixed(2)}°N, {hoverInfo.lon.toFixed(2)}°E ·{" "}
            {hoverInfo.val === null ? "Land Mask" : `${hoverInfo.val.toFixed(3)} ${layerMeta.unit}`}
          </div>
        )}
      </div>

      {/* Colorbar & Legend */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14, flexWrap: "wrap" }}>
        <div style={{ flex: 1, minWidth: 210 }}>
          <div
            style={{
              height: 10,
              borderRadius: 999,
              background: cssGradient(layerMeta.colormap),
              border: "1px solid rgba(255,255,255,0.14)",
            }}
          />
          <div
            className="mono"
            style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-secondary)", marginTop: 4 }}
          >
            <span>{cMin.toFixed(2)} {layerMeta.unit}</span>
            <span>{((cMin + cMax) * 0.5).toFixed(2)}</span>
            <span>{cMax.toFixed(2)} {layerMeta.unit}</span>
          </div>
        </div>
        <div style={{ display: "flex", gap: 14, fontSize: 11.5, color: "var(--text-secondary)" }}>
          <span>● <span style={{ color: "#2dd4bf" }}>Argo Casts (±1d)</span></span>
          <span>┈ <span style={{ color: "#fbbf24" }}>Active Transect</span></span>
          <span>◎ <span style={{ color: "#38bdf8" }}>Inspected Pixel</span></span>
        </div>
      </div>
    </div>
  );
}
