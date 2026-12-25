export type MapLayer =
  | "temp"
  | "uncertainty"
  | "argo_delta"
  | "glorys"
  | "residual"
  | "tchp"
  | "d20"
  | "inversion"
  | "thermo_norm"
  | "halo_norm"
  | "ekman_norm"
  | "sst"
  | "sss"
  | "ssh";

export interface LayerMeta {
  id: MapLayer;
  label: string;
  unit: string;
  colormap: "thermal" | "viridis" | "diverging" | "plasma";
  hasDepth: boolean;
  description: string;
}

export const LAYER_CATALOG: LayerMeta[] = [
  {
    id: "temp",
    label: "STERIC-JEPA Temp",
    unit: "°C",
    colormap: "thermal",
    hasDepth: true,
    description: "Argo-calibrated 3D reconstructed subsurface ocean temperature",
  },
  {
    id: "uncertainty",
    label: "90% Conformal Half-Width",
    unit: "±°C",
    colormap: "plasma",
    hasDepth: true,
    description: "Depth & sub-basin calibrated 90% prediction uncertainty bound",
  },
  {
    id: "argo_delta",
    label: "Stage-2 Argo Debias (ΔT)",
    unit: "°C",
    colormap: "diverging",
    hasDepth: true,
    description: "Sim-to-real residual removing GLORYS12 mixed-layer/coastal bias",
  },
  {
    id: "tchp",
    label: "Cyclone Heat Potential (TCHP)",
    unit: "kJ/cm²",
    colormap: "plasma",
    hasDepth: false,
    description: "Integrated upper-ocean heat >26°C driving rapid cyclone intensification",
  },
  {
    id: "d20",
    label: "D20 Isotherm Depth",
    unit: "m",
    colormap: "viridis",
    hasDepth: false,
    description: "Depth of the 20°C thermocline proxy (upwelling / Rossby wave signal)",
  },
  {
    id: "inversion",
    label: "BoB Thermal Inversion",
    unit: "°C",
    colormap: "plasma",
    hasDepth: false,
    description: "Subsurface warm pocket trapped beneath Bay of Bengal freshwater barrier layer",
  },
  {
    id: "halo_norm",
    label: "z_halo Embedding",
    unit: "‖z‖₂",
    colormap: "viridis",
    hasDepth: false,
    description: "Halosteric & barrier-layer latent subspace energy",
  },
  {
    id: "thermo_norm",
    label: "z_thermo Embedding",
    unit: "‖z‖₂",
    colormap: "viridis",
    hasDepth: false,
    description: "Thermosteric & baroclinic eddy latent subspace energy",
  },
  {
    id: "ekman_norm",
    label: "z_ekman Embedding",
    unit: "‖z‖₂",
    colormap: "viridis",
    hasDepth: false,
    description: "Wind-curl & mixed-layer entrainment latent energy",
  },
  {
    id: "glorys",
    label: "GLORYS12 Target",
    unit: "°C",
    colormap: "thermal",
    hasDepth: true,
    description: "Copernicus GLORYS12V1 reanalysis target temperature",
  },
  {
    id: "sst",
    label: "Surface SST (OSTIA)",
    unit: "°C",
    colormap: "thermal",
    hasDepth: false,
    description: "Daily gap-filled sea surface temperature input",
  },
  {
    id: "sss",
    label: "Surface SSS (SMAP/SMOS)",
    unit: "PSU",
    colormap: "viridis",
    hasDepth: false,
    description: "Sea surface salinity showing Bay of Bengal freshwater plume",
  },
  {
    id: "ssh",
    label: "Surface SSH (DUACS)",
    unit: "m",
    colormap: "diverging",
    hasDepth: false,
    description: "Absolute dynamic topography combining thermosteric + halosteric height",
  },
];

export interface MetaResponse {
  lats: number[];
  lons: number[];
  depths_m: number[];
  num_days: number;
  train_days: number[];
  val_days: number[];
  test_days: number[];
  dates_iso?: string[] | null;
  data_source?: string;
  subbasin_map: number[][];
  ocean_mask: number[][];
}

export interface SimulateResponse {
  lat: number;
  lon: number;
  depths_m: number[];
  perturbed_temp_c: number[];
  delta_temp_15_c: number[];
  deltas: {
    tchp_kj_cm2: number;
    d20_m: number;
    bob_inversion_c: number;
    barrier_prob: number;
  };
  latent_delta: {
    thermo: number;
    halo: number;
    ekman: number;
  };
}

export interface ArgoMarker {
  lat: number;
  lon: number;
  day_idx: number;
  subbasin: string;
  n_pts: number;
}

export interface SliceResponse {
  day_idx: number;
  depth_idx: number;
  layer: MapLayer;
  vmin: number;
  vmax: number;
  grid: (number | null)[][];
  argo_markers: ArgoMarker[];
}

export interface TransectResponse {
  day_idx: number;
  axis: "lat" | "lon";
  fixed_coord: number;
  coords: number[];
  depths_m: number[];
  temp_matrix: (number | null)[][];
  uncertainty_matrix: (number | null)[][];
  argo_delta_matrix: (number | null)[][];
}

export interface ProfileResponse {
  lat: number;
  lon: number;
  subbasin: string;
  depths_m: number[];
  pred_temp_c: number[];
  low_90_c: number[];
  high_90_c: number[];
  glorys_temp_c: number[];
  clim_temp_c: number[];
  continuous_profile: {
    depths_m: number[];
    pred_temp_c: number[];
    low_90_c: number[];
    high_90_c: number[];
  };
  nearest_argo: {
    lat: number;
    lon: number;
    day_idx: number;
    distance_deg: number;
    depths_m: number[];
    temps_c: number[];
  } | null;
  surface: {
    sst_c: number;
    sss_psu: number | null;
    ssh_m: number | null;
  };
  diagnostics: {
    tchp_kj_cm2: number;
    d20_m: number;
    bob_inversion_c: number;
    eta_thermo: number;
    eta_halo: number;
    mld_m: number;
    barrier_prob: number;
  };
  latent_energy: {
    thermo: number;
    halo: number;
    ekman: number;
  };
}

export interface HealthResponse {
  status: string;
  model: string;
  domain: string;
  mode: string;
  data_source?: string;
  kaggle_t4_metrics?: KaggleMetrics | null;
}

export interface KaggleMetrics {
  rmse: number;
  mae?: number;
  bias?: number;
  r: number;
  n?: number;
  bob_rmse?: number;
  as_rmse?: number;
  crps?: number;
  picp_90?: number;
  device?: string;
  data_source?: string;
}

export interface BenchmarkResponse {
  n_test_casts: number;
  n_obs_points: number;
  models: {
    name: string;
    rmse: number;
    bias: number;
    r: number;
    crps?: number;
    picp_90?: number;
    bob_rmse?: number;
    as_rmse?: number;
  }[];
  depth_bands: {
    band: string;
    climatology_rmse: number;
    glorys_rmse: number;
    steric_stage1_rmse: number;
    steric_full_rmse: number;
    count: number;
  }[];
  kaggle_t4_metrics?: KaggleMetrics | null;
}
