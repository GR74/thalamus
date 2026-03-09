"""Pipeline configuration with Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, field_validator


class FilterConfig(BaseModel):
    l_freq: float = 1.0
    h_freq: float = 250.0
    line_freq: float = 60.0
    notch_harmonics: list[float] = [60, 120, 180]


class TimeWindows(BaseModel):
    baseline: list[float] = [-120, -60]
    preictal: list[float] = [-10, 0]
    onset: list[float] = [0, 10]
    propagation: list[float] = [10, 60]
    termination_before_end: float = 20


class FrequencyBands(BaseModel):
    delta: list[float] = [1, 4]
    theta: list[float] = [4, 8]
    alpha: list[float] = [8, 13]
    beta: list[float] = [13, 30]
    low_gamma: list[float] = [30, 60]
    high_gamma: list[float] = [60, 120]
    ripple: list[float] = [120, 250]

    def as_dict(self) -> dict[str, tuple[float, float]]:
        return {
            name: (band[0], band[1])
            for name, band in self.model_dump().items()
        }


class TFRConfig(BaseModel):
    freqs_dense_range: list[float] = [1, 120]
    freqs_sparse_range: list[float] = [120, 250]
    n_freqs_dense: int = 60
    n_freqs_sparse: int = 10
    method: str = "morlet"

    def get_freqs(self) -> np.ndarray:
        dense = np.linspace(
            self.freqs_dense_range[0],
            self.freqs_dense_range[1],
            self.n_freqs_dense,
        )
        sparse = np.linspace(
            self.freqs_sparse_range[0],
            self.freqs_sparse_range[1],
            self.n_freqs_sparse,
        )
        return np.unique(np.concatenate([dense, sparse]))

    def get_n_cycles(self, freqs: np.ndarray) -> np.ndarray:
        return np.clip(freqs / 2.0, 3, 12)


class GammaOnsetConfig(BaseModel):
    threshold_k: float = 3.0
    min_duration_ms: float = 150.0
    band: list[float] = [30, 100]


class ConnectivityConfig(BaseModel):
    metrics: list[str] = ["coh", "pli"]
    window_sec: float = 4.0
    overlap: float = 0.75


class NetworkConfig(BaseModel):
    threshold_percentile: float = 75.0
    metrics: list[str] = [
        "strength",
        "betweenness",
        "eigenvector",
        "clustering",
        "modularity",
        "participation_coef",
    ]


class BadChannelConfig(BaseModel):
    flatline_threshold: float = 1e-7
    kurtosis_threshold: float = 5.0
    line_noise_ratio_threshold: float = 4.0
    variance_zscore_threshold: float = 3.0


class ArtifactConfig(BaseModel):
    amplitude_threshold_uv: float = 1000.0  # reject segments with amplitude > this (microvolts)
    gradient_threshold_uv: float = 200.0  # reject segments with gradient > this
    window_sec: float = 1.0  # window size for artifact detection
    overlap: float = 0.5
    min_clean_duration_sec: float = 2.0  # minimum clean segment length to keep
    use_ica: bool = False  # optional ICA-based artifact removal
    ica_n_components: int = 20
    ica_max_iter: int = 500


class RecruitmentConfig(BaseModel):
    soz_roi: str = "left_hippocampus"
    min_onset_snr: float = 2.0
    velocity_min_distance_mm: float = 5.0
    interictal_buffer_sec: float = 10.0


class CrossCorrelationConfig(BaseModel):
    max_lag_ms: float = 500.0
    min_correlation: float = 0.1


class DirectionalConfig(BaseModel):
    method: str = "psi"
    n_fft: int = 512
    band: list[float] = [30, 100]


class PACConfig(BaseModel):
    phase_band: list[float] = [4, 8]
    amp_band: list[float] = [30, 100]
    method: str = "tort"
    n_bins: int = 18


class HubConfig(BaseModel):
    threshold_percentile: float = 75.0
    weight_strength: float = 0.4
    weight_betweenness: float = 0.3
    weight_participation: float = 0.3
    connector_threshold: float = 0.3


class HFOConfig(BaseModel):
    ripple_band: list[float] = [80, 250]
    fast_ripple_band: list[float] = [250, 500]
    min_duration_ms: float = 20.0
    max_duration_ms: float = 500.0
    min_cycles: int = 4
    threshold_sd: float = 3.0
    merge_gap_ms: float = 10.0
    min_peak_amplitude_sd: float = 3.0


class PathsConfig(BaseModel):
    bids_root: str = "data/raw"
    derivatives: str = "data/derivatives"
    metadata: str = "data/metadata"
    figures: str = "figures"
    results: str = "results"

    def resolve(self, project_root: Path) -> dict[str, Path]:
        return {
            name: project_root / path
            for name, path in self.model_dump().items()
        }


class PipelineConfig(BaseModel):
    sampling_rate: float = 1000.0
    filters: FilterConfig = FilterConfig()
    reference: str = "bipolar"
    time_windows: TimeWindows = TimeWindows()
    frequency_bands: FrequencyBands = FrequencyBands()
    tfr: TFRConfig = TFRConfig()
    gamma_onset: GammaOnsetConfig = GammaOnsetConfig()
    connectivity: ConnectivityConfig = ConnectivityConfig()
    network: NetworkConfig = NetworkConfig()
    bad_channel_detection: BadChannelConfig = BadChannelConfig()
    artifacts: ArtifactConfig = ArtifactConfig()
    recruitment: RecruitmentConfig = RecruitmentConfig()
    cross_correlation: CrossCorrelationConfig = CrossCorrelationConfig()
    directional: DirectionalConfig = DirectionalConfig()
    pac: PACConfig = PACConfig()
    hub_detection: HubConfig = HubConfig()
    hfo: HFOConfig = HFOConfig()
    paths: PathsConfig = PathsConfig()

    # Set at runtime, not from YAML
    project_root: Path = Path(".")

    class Config:
        arbitrary_types_allowed = True

    @field_validator("reference")
    @classmethod
    def validate_reference(cls, v: str) -> str:
        if v not in ("bipolar", "car"):
            raise ValueError(f"reference must be 'bipolar' or 'car', got '{v}'")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)
        config = cls(**data)
        config.project_root = path.parent.parent  # config/ -> project root
        return config

    def get_path(self, name: str) -> Path:
        paths = self.paths.resolve(self.project_root)
        return paths[name]
