import argparse
from pathlib import Path

import torch

from .config import COMPARISON_WINDOW, DEFAULT_QC, RAW, RESULTS, SEARCH_TRIALS, TRIAL_EPOCHS, Config, Run
from .pipeline import JOBS, execute


def parser():
    p = argparse.ArgumentParser(description="GNSS displacement forecasting with DA-GAT-BiLSTM")
    p.add_argument("job", choices=JOBS, nargs="?", default="main")

    data = p.add_argument_group("Station data")
    data.add_argument("--input", type=Path, default=RAW)
    data.add_argument("--qc", choices=("displacement", "local", "detrended"), default=DEFAULT_QC)
    data.add_argument("--gap-sites", nargs="+", type=str.upper, help="Main stations for the gap study")
    data.add_argument("--refresh", action="store_true", help="Rebuild daily data and features")

    model = p.add_argument_group("Forecast configuration")
    model.add_argument("--datum", choices=("origin", "train", "rolling", "harmonic"), default=Config.datum)
    model.add_argument("--window", type=int, default=Config.window)
    model.add_argument("--comparison-window", type=int, default=COMPARISON_WINDOW)
    model.add_argument("--k", type=int, default=Config.k)
    model.add_argument("--reselect", action="store_true", help="Apply validation choices in all")

    train = p.add_argument_group("Training and optimization")
    train.add_argument("--device", choices=("cpu", "cuda"), default=Run.device)
    train.add_argument("--epochs", type=int, default=Run.epochs)
    train.add_argument("--patience", type=int, default=Run.patience)
    train.add_argument("--micro", type=int, default=Run.micro)
    train.add_argument("--seed", type=int, default=Run.seed)
    train.add_argument("--trials", type=int, default=SEARCH_TRIALS)
    train.add_argument("--trial-epochs", type=int, default=TRIAL_EPOCHS)
    train.add_argument("--tune-main", action="store_true", help="Run TPE before main training")

    output = p.add_argument_group("Research outputs")
    output.add_argument("--output", type=Path, default=RESULTS)
    output.add_argument("--quality-site", type=str.upper, help="Station for the preprocessing figure")
    output.add_argument("--no-plots", action="store_true")
    output.add_argument("--export", action="store_true", help="Export station CSVs in a ZIP")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if min(args.epochs, args.micro, args.patience, args.k, args.window, args.trial_epochs) < 1:
        p.error("Epochs, batch size, patience, neighbor count and window must be positive")
    if args.comparison_window < 4:
        p.error("The comparison window must span at least four days")
    if args.trials < 0 or (args.trials == 0 and (args.job in ("hpo", "loss", "all") or args.tune_main)):
        p.error("Optimization requires at least one trial")
    if args.reselect and args.job != "all":
        p.error("--reselect requires all")
    execute(args)
