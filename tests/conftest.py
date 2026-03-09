"""Shared fixtures for pipeline tests."""

import sys
from pathlib import Path

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig
from src.simulation.synthetic import (
    SyntheticPatientSpec,
    SyntheticResult,
    generate_synthetic_patient,
)


@pytest.fixture(scope="session")
def config() -> PipelineConfig:
    return PipelineConfig.from_yaml(PROJECT_ROOT / "config" / "base.yaml")


@pytest.fixture(scope="session")
def synthetic_result() -> SyntheticResult:
    """Generate a small synthetic patient for testing (1 seizure, short duration)."""
    spec = SyntheticPatientSpec(
        patient_id="test",
        n_seizures=1,
        recording_duration=120.0,
    )
    return generate_synthetic_patient(spec, rng_seed=99)


@pytest.fixture(scope="session")
def spec() -> SyntheticPatientSpec:
    return SyntheticPatientSpec(
        patient_id="test",
        n_seizures=1,
        recording_duration=120.0,
    )
