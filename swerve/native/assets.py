"""Paths are relative to this checkout unless the caller supplies an override."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / 'evaluation/inputs'


def asset(name, default):
    return Path(os.environ.get(name, ROOT / default)).expanduser().resolve()


MINWM_SOURCE = asset('SWERVE_MINWM_SOURCE', 'external/minWM')
MINWM_CHECKPOINT = asset('SWERVE_MINWM_CHECKPOINT', MINWM_SOURCE / 'ckpts/Wan21/Action2V/dmd/model.pt')
HY_SOURCE = asset('SWERVE_HY_SOURCE', 'external/HY-WorldPlay')
HY_BASE = asset('SWERVE_HY_BASE', 'models/HunyuanVideo-1.5')
HY_ACTION = asset('SWERVE_HY_ACTION', 'models/HY-WorldPlay/ar_distilled_action_model/model.safetensors')
VIPE_CACHE = asset('SWERVE_VIPE_CACHE', 'models/vipe')
METRIC_CACHE = asset('SWERVE_METRIC_CACHE', 'models/metrics')
VBENCH_CACHE = asset('SWERVE_VBENCH_CACHE', 'models/vbench')
