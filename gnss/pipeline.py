import hashlib
import json
from dataclasses import replace

import pandas as pd

from .analysis.metrics import summarize
from .analysis.spatial import attention_report, graph_report, region_report
from .config import DATA_VERSION, Config, Run
from .experiments.forecasting import run_neural
from .experiments.studies import run_experiment
from .experiments.tuning import search
from .preprocessing.features import build_features
from .preprocessing.stations import prepare
from .preprocessing.windows import Network
from .training.prediction import predict

STAGES = ("window", "k", "main", "loss", "ablation", "compare", "hpo", "gaps")
JOBS = ("prepare", "features", *STAGES, "evaluate", "report", "all")


def dataset(args, folder, k, *, gaps=False):
    if not args.input.is_dir():
        raise FileNotFoundError(f"Missing tenv3 directory {args.input}")
    refresh = args.refresh or args.job == "prepare" or not (folder / "daily.npz").exists()
    version = folder / "version.json"
    subset = sorted({s.upper() for s in args.gap_sites}) if args.gap_sites and gaps else None
    expected = dict(version=DATA_VERSION, qc=args.qc, gaps=gaps, main_subset=subset)
    if version.exists():
        old_version = json.loads(version.read_text(encoding="utf8"))
        old_version.setdefault("main_subset", None)
        refresh |= old_version != expected
    else:
        refresh = True
    if not refresh:
        old = pd.read_csv(folder / "screening.csv", dtype=str)
        current = sorted(
            hashlib.sha256(f.read_bytes()).hexdigest()
            for f in args.input.iterdir()
            if f.suffix.lower() in (".txt", ".tenv3")
        )
        refresh = sorted(old.sha256) != current
    if refresh:
        if args.job in ("evaluate", "report"):
            raise ValueError("Input or preprocessing version changed. Use a matching run directory.")
        prepare(args.input, folder, gaps, args.qc, subset)
    if args.job == "prepare":
        return None
    complete = all((folder / name).exists() for name in ("features.npy", "transform.npz", "features.json"))
    if (
        refresh
        or not complete
        or args.job == "features"
        or (folder / "features.npy").stat().st_mtime < (folder / "daily.npz").stat().st_mtime
    ):
        build_features(folder)
    net = Network(folder)
    if args.job not in ("evaluate", "report"):
        graph_report(net, folder, k)
    return net


def spatial_analysis(net, folder):
    region_report(net, folder)
    if (folder / "attention.csv").exists():
        attention_report(net, folder)


def run_main(args, net, cfg, run, folder):
    if args.job in ("evaluate", "report"):
        manifest = json.loads((folder / "training.json").read_text(encoding="utf8"))
        if manifest.get("signature") != net.signature:
            raise ValueError("Dataset does not match this run")
        graph_report(net, net.folder, manifest["config"]["k"])
        if args.job == "evaluate":
            predict(net, run, folder)
        summarize(net, folder, export=args.export)
    else:
        if args.tune_main:
            cfg, _ = search(net, cfg, run, folder / "tpe", "tpe", args.trials, args.trial_epochs)
        run_neural(net, cfg, run, folder, export=args.export)
    spatial_analysis(net, folder)
    if not args.no_plots:
        from .analysis.figures import main_plots

        main_plots(net, folder, args.quality_site)


def run_gaps(args, net, cfg, run, folder):
    inventory = pd.read_csv(net.folder / "screening.csv")
    count = int((inventory.status == "high_missing").sum())
    folder.mkdir(exist_ok=True, parents=True)
    status = dict(high_missing=count, main_stations=len(net.sites), requested_subset=args.gap_sites)
    (folder / "inventory.json").write_text(json.dumps(status, indent=2), encoding="utf8")
    if not count:
        print("[Gaps] Skipped | No eligible high-missing stations", flush=True)
        return
    candidates = dataset(args, folder.parent / "gap_cache", cfg.k, gaps=True)
    run_neural(candidates, cfg, run, folder, export=args.export)
    spatial_analysis(candidates, folder)
    if not args.no_plots:
        from .analysis.figures import gap_plot

        gap_plot(folder)


def run_study(job, args, net, cfg, run, folder):
    choice = run_experiment(job, net, cfg, run, folder, args)
    if args.reselect and job == "window":
        cfg = replace(cfg, window=choice)
        args.comparison_window = choice
    elif args.reselect and job == "k":
        cfg = replace(cfg, k=choice)
        graph_report(net, net.folder, cfg.k)
    if not args.no_plots:
        from .analysis.figures import experiment_plots

        experiment_plots(job, folder)
    return cfg


def execute(args):
    cfg = Config(window=args.window, k=args.k, datum=args.datum)
    run = Run(
        epochs=args.epochs, patience=args.patience, micro=args.micro, seed=args.seed, device=args.device
    )
    root = args.output.resolve() / args.qc
    cache = root / "cache"
    print(f"[Run] {args.job} | {args.qc} | {args.device}", flush=True)
    net = dataset(args, cache, cfg.k)
    if args.job == "prepare" and not args.no_plots:
        from .analysis.figures import quality_plot

        quality_plot(cache, cache, args.quality_site)
    if args.job in ("prepare", "features"):
        print(f"[Done] {args.job} | {cache}", flush=True)
        return

    stages = STAGES if args.job == "all" else (args.job,)
    for index, job in enumerate(stages, 1):
        print(f"[Stage {index}/{len(stages)}] {job}", flush=True)
        if job in ("main", "evaluate", "report"):
            run_main(args, net, cfg, run, root / "main")
        elif job == "gaps":
            run_gaps(args, net, cfg, run, root / job)
        else:
            cfg = run_study(job, args, net, cfg, run, root / job)
    print(f"[Done] {args.job} | {root}", flush=True)
