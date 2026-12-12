"""Project-wide paths, seeds and constants."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"

for _p in (DATA_PROC, MODELS, FIG, RES):
    try:
        _p.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only location, e.g. the non-root serving container: nothing is written there
        pass

SEED = 42
SEEDS = [0, 1, 2, 3, 4]  # >= 5 runs wherever randomness matters
N_BOOT = 20  # bootstrap samples for clustering stability (assignment minimum)
N_BOOT_CI = 1000  # bootstrap samples for 95% confidence intervals

# Minimum pickups over Jan-Jun 2015 for a zone to get a reliable profile
MIN_TRIPS_PER_ZONE = 1000

# Days that are "rare" for the generative stage (NYC, Jan-Jun 2015)
HOLIDAYS = {
    "2015-01-01": "New Year",
    "2015-01-19": "MLK Day",
    "2015-02-16": "Presidents Day",
    "2015-04-05": "Easter",
    "2015-05-25": "Memorial Day",
}
SNOW_DAYS = {
    # Winter storm Juno: travel ban from 23:00 on 26 Jan, lifted 27 Jan morning
    "2015-01-26": "Blizzard Juno (eve)",
    "2015-01-27": "Blizzard Juno",
    "2015-02-02": "Snowstorm",
    "2015-03-05": "Snowstorm",
}

RARE_DEVIATION_RATIO = 3.0  # special day is 'rare' if its profile deviates > 3x a typical day

# Midtown Manhattan reference point (Times Square) for the infrastructure proxy
MIDTOWN_LATLON = (40.7580, -73.9855)
AIRPORT_ZONES = {1, 132, 138}  # EWR, JFK, LaGuardia


def set_seed(seed: int = SEED) -> None:
    """Fix every source of randomness we use."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # API image does not ship torch
        pass
