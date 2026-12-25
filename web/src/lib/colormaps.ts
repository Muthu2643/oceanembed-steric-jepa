export type ColormapName = "thermal" | "viridis" | "diverging" | "plasma";

type RGB = [number, number, number];

const STOPS: Record<ColormapName, RGB[]> = {
  thermal: [
    [10, 22, 66],
    [22, 78, 138],
    [14, 152, 168],
    [98, 204, 132],
    [244, 212, 72],
    [245, 114, 38],
    [186, 26, 48],
  ],
  viridis: [
    [48, 18, 59],
    [62, 73, 137],
    [38, 130, 142],
    [53, 183, 121],
    [181, 222, 43],
    [253, 231, 37],
  ],
  plasma: [
    [13, 8, 135],
    [106, 0, 168],
    [177, 42, 144],
    [225, 100, 98],
    [252, 166, 54],
    [240, 249, 33],
  ],
  diverging: [
    [23, 78, 166],
    [92, 155, 226],
    [232, 241, 248],
    [245, 148, 108],
    [186, 28, 36],
  ],
};

export function sampleColormap(name: ColormapName, tRaw: number): RGB {
  const stops = STOPS[name];
  const t = Math.max(0, Math.min(1, tRaw));
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(c0[0] + frac * (c1[0] - c0[0])),
    Math.round(c0[1] + frac * (c1[1] - c0[1])),
    Math.round(c0[2] + frac * (c1[2] - c0[2])),
  ];
}

export function cssGradient(name: ColormapName): string {
  const stops = STOPS[name]
    .map((rgb, i) => `rgb(${rgb[0]},${rgb[1]},${rgb[2]}) ${Math.round((i / (STOPS[name].length - 1)) * 100)}%`)
    .join(", ");
  return `linear-gradient(90deg, ${stops})`;
}
