from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
GEO = DATA / "geo"
RESULTS = DATA / "results"
DEFAULT_QC = "local"

FIRST = pd.Timestamp("2000-01-01")
END = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(0.7 * 366))
TRAIN_END = pd.Timestamp("2015-01-01")
VAL_END = pd.Timestamp("2020-01-01")
MJD0 = pd.Timestamp("1858-11-17")
GAP = 30
LOCAL_DAYS = 30
LOCAL_MIN_OBS = 5
SD_DAYS = 30
SD_MIN_OBS = 15
DATA_VERSION = 3

H = 7
AXES = ("E", "N", "U")
K_VALUES = (5, 8, 10, 12, 15, 20)
WINDOWS = (7, 14, 30, 60, 90, 120, 180)
INPUT_WINDOW = 60
COMPARISON_WINDOW = INPUT_WINDOW
SEARCH_TRIALS = 12
TRIAL_EPOCHS = 10


class Split(Enum):
    VALIDATION = (1, "val_limit")
    TEST = (2, "test_limit")

    def __init__(self, index, limit_key):
        self.index = index
        self.limit_key = limit_key
        self.label = self.name.lower()
        self.filename = f"{self.label}_predictions.npz"


@dataclass(frozen=True)
class Config:
    model: str = "full"
    loss: str = "direction"
    datum: str = "origin"
    window: int = INPUT_WINDOW
    k: int = 10
    hidden: int = 256
    graph_dim: int = 128
    lstm: int = 512
    depth: int = 3
    heads: int = 4
    dropout: float = 0.25
    batch: int = 64
    lr: float = 0.002
    alpha: float = 0.1
    beta: float = 0.1
    gamma: float = 0.05
    delta: float = 0.01


@dataclass
class Run:
    epochs: int = 200
    patience: int = 30
    micro: int = 2
    seed: int = 42
    train_limit: int = 0
    val_limit: int = 0
    test_limit: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
