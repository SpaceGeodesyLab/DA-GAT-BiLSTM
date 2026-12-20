import gzip
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.dates import DateFormatter, YearLocator

from gnss.config import AXES, GEO, SD_DAYS, TRAIN_END, VAL_END

COLORS = ("#11788d", "#c94f39", "#7160a8")
NAMES = ("East", "North", "Up")
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "axes.axisbelow": True,
    }
)


def save(fig, path, name):
    fig.tight_layout()
    fig.savefig(path / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def gap_plot(folder):
    frame = pd.read_csv(folder / "missingness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for j, ax in enumerate(axes):
        s = frame[frame.axis == AXES[j]].dropna(subset=["mae_mm"])
        ax.scatter(s.missing_pct, s.mae_mm, s=13, color=COLORS[j], alpha=0.7)
        if s.missing_pct.nunique() > 1:
            grid = np.linspace(s.missing_pct.min(), s.missing_pct.max())
            ax.plot(grid, np.polyval(np.polyfit(s.missing_pct, s.mae_mm, 1), grid), "k--", lw=1)
        ax.set(title=NAMES[j], xlabel="Missing days (%)", ylabel="MAE (mm)")
    save(fig, folder, "missingness")


def attention_plot(net, folder):
    import shapely

    edges = pd.read_csv(folder / "top20.csv")
    region = pd.DataFrame(net.coords[:, :2], index=net.sites, columns=["lat", "lon"])
    region = region[region.lat.between(32, 42) & region.lon.between(-125, -114)]
    fig, ax = plt.subplots(figsize=(8, 7))
    if (GEO / "faults.jsonl.gz").exists():
        with gzip.open(GEO / "faults.jsonl.gz", "rt", encoding="utf8") as f:
            traces = shapely.get_parts(shapely.from_geojson(np.fromiter(f, dtype=object)))
        ax.add_collection(
            LineCollection(
                [np.asarray(line.coords) for line in traces], colors="#b27757", linewidths=0.35, alpha=0.55
            )
        )
    for row in edges.itertuples():
        ax.annotate(
            "",
            (row.dst_lon, row.dst_lat),
            (row.src_lon, row.src_lat),
            arrowprops=dict(
                arrowstyle="->", color=COLORS[0], lw=1.1, alpha=0.75, connectionstyle="arc3,rad=0.10"
            ),
        )
    ax.scatter(region.lon, region.lat, color="#162539", s=18, zorder=3)
    label_offsets = {
        "ROCK": (-45, 12),
        "CSN1": (-43, 29),
        "JPLM": (8, 23),
        "BKMS": (-52, -2),
        "WHC1": (-37, -24),
        "SPMS": (22, 7),
        "TRAK": (13, -11),
        "BLYT": (-12, 11),
        "CRRS": (7, -10),
        "MONP": (-25, -14),
        "RSTP": (-13, 15),
    }
    for name, row in region.iterrows():
        ax.annotate(
            name,
            (row.lon, row.lat),
            xytext=label_offsets.get(name, (4, 5)),
            textcoords="offset points",
            fontsize=8,
            color="#162539",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.75, alpha=0.91),
            arrowprops=dict(arrowstyle="-", color="#52637c", lw=0.65),
        )
    ax.set(
        xlim=(-125, -114),
        ylim=(32, 42),
        xlabel="Longitude (degrees)",
        ylabel="Latitude (degrees)",
        title="San Andreas region   /   Top 20% of mean attention weights",
    )
    save(fig, folder, "san_andreas")


def quality_plot(cache, folder, site=None):
    with np.load(cache / "daily.npz") as data:
        sites = data["sites"].tolist()
        if site is None:
            if "0OSK" not in sites:
                return
            site = "0OSK"
        if site not in sites:
            raise ValueError(f"Station {site} is not in the prepared network")
        i = sites.index(site)
        dates = pd.DatetimeIndex(data["dates"])
        raw, obs = data["raw"][:, i], data["obs"][:, i]
        raw_sd, clean_sd = data["raw_sd"][:, i], data["clean_sd"][:, i]
    table = pd.read_csv(cache / "quality.csv", dtype={"station": str})
    stats = table[table.station == site].set_index("axis")
    output = pd.DataFrame({"date": dates})
    fig, axes = plt.subplots(3, 2, figsize=(11.4, 7.2), sharex=True)
    for j, (a, b) in enumerate(axes):
        axis = AXES[j]
        output[f"{axis}_raw_mm"] = raw[:, j]
        output[f"{axis}_processed_mm"] = obs[:, j]
        output[f"{axis}_raw_sd_mm"] = raw_sd[:, j]
        output[f"{axis}_processed_sd_mm"] = clean_sd[:, j]
        for col, (ax, before, after) in enumerate(((a, raw, obs), (b, raw_sd, clean_sd))):
            ax.axvspan(TRAIN_END, VAL_END, color="#eaf1f6", zorder=-1)
            for cut in (TRAIN_END, VAL_END):
                ax.axvline(cut, ls="--", lw=0.8, color="#617487")
            ax.plot(dates, before[:, j], color="#8794a2", lw=0.8, label="Raw")
            ax.plot(dates, after[:, j], color=COLORS[j], lw=0.6, label="Processed")
            ax.set_title(f"({chr(97 + j * 2 + col)}) {NAMES[j]}", loc="left", fontsize=10)
            ax.set_xlim(dates[0], dates[-1])
            ax.xaxis.set_major_locator(YearLocator(5))
            ax.xaxis.set_major_formatter(DateFormatter("%Y"))
        a.set_ylabel("Displacement (mm)")
        b.set_ylabel("Rolling SD (mm)")
        b.set_ylim(bottom=0)
        change = stats.loc[axis, "std_drop_pct"]
        if np.isfinite(change):
            b.set_title(f"Mean SD reduction  {change:.2f}%", loc="right", fontsize=9)
    axes[0, 0].legend(loc="best", ncol=2, fontsize=8)
    fig.suptitle(f"{site}     |     Daily displacement and {SD_DAYS}-day SD of detrended residuals")
    for ax in axes[-1]:
        ax.set_xlabel("Year")
    output.to_csv(folder / f"{site}_quality.csv", index=False)
    save(fig, folder, f"{site}_quality")


def main_plots(net, folder, quality_site=None):
    daily = (
        pd.read_csv(net.folder / "screening.csv", dtype={"station": str})
        .set_index("station")
        .loc[net.sites]
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 2]})
    left.hist(daily.missing_pct, bins=12, color=COLORS[0], edgecolor="white")
    left.set(xlabel="Missing days (%)", ylabel="Stations")
    if (GEO / "land110.npz").exists():
        with np.load(GEO / "land110.npz") as land:
            polygons = np.split(land["vertices"], land["bounds"][:-1])
        right.add_collection(
            PolyCollection(polygons, facecolors="#edf1ed", edgecolors="#b8c3c7", linewidth=0.3, zorder=0)
        )
    edges = pd.read_csv(net.folder / "graph.csv", dtype={"source": str, "target": str})
    for src, dst in zip(edges.source, edges.target):
        pair = daily.loc[[src, dst]]
        if abs(pair.lon.iloc[0] - pair.lon.iloc[1]) < 180:
            right.plot(pair.lon, pair.lat, color="#9eacbc", alpha=0.4, lw=0.5)
    dots = right.scatter(
        daily.lon,
        daily.lat,
        c=daily.missing_pct,
        cmap="viridis",
        s=16,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    fig.colorbar(dots, ax=right, pad=0.02, label="Missing days (%)")
    right.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (degrees)", ylabel="Latitude (degrees)")
    save(fig, folder, "network")
    quality_plot(net.folder, folder, quality_site)
    lag = pd.read_csv(net.folder / "spatial_lag.csv")
    moran = pd.read_csv(net.folder / "moran.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for j, ax in enumerate(axes):
        c = AXES[j]
        ax.scatter(lag[c], lag[c + "_lag"], s=14, color=COLORS[j])
        ax.set(
            xlabel="Standardized displacement",
            ylabel="Spatial lag",
            title=f"{NAMES[j]}   /   Moran's I = {moran.moran_i[j]:.3f}",
        )
    save(fig, folder, "moran")
    if (folder / "ELKO.csv").exists():
        df = pd.read_csv(folder / "ELKO.csv", parse_dates=["target_date"])
        lag = pd.read_csv(folder / "ELKO_lag.csv")
        fig, axes = plt.subplots(3, 3, figsize=(13, 7), gridspec_kw={"width_ratios": [2, 1, 1]})
        for j, (a, b, d) in enumerate(axes):
            c = AXES[j]
            obs, pred = df[c + "_obs_mm"], df[c + "_pred_mm"]
            a.plot(df.target_date, obs, color="#7d899b", lw=1.0, label="Observed")
            a.plot(df.target_date, pred, color=COLORS[j], lw=0.75, label="Day 1 forecast")
            a.set_ylabel(f"{NAMES[j]} (mm)")
            a.set_xlim(
                pd.Timestamp(df.target_date.min().year, 1, 1), df.target_date.max() + pd.Timedelta(days=7)
            )
            a.xaxis.set_major_locator(YearLocator())
            a.xaxis.set_major_formatter(DateFormatter("%Y"))
            b.hist((pred - obs).dropna(), bins=35, color=COLORS[j])
            b.set_xlabel("Residual (mm)")
            vals = lag[lag.axis == c]
            d.plot(vals.lag_days, vals.correlation, color=COLORS[j], marker=".", lw=1)
            d.set(xlabel="Lag (days)", ylabel="Correlation")
        axes[0, 0].legend()
        save(fig, folder, "ELKO")
    with np.load(folder / "test_predictions.npz") as f:
        pred, obs = f["prediction_mm"], f["observation_mm"]
    scores = pd.read_csv(folder / "metrics.csv").query("method == 'model'").set_index("axis")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for j, ax in enumerate(axes):
        x, y = obs[..., j], pred[..., j]
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.any():
            ax.hexbin(x[valid], y[valid], gridsize=70, mincnt=1, bins="log", cmap="viridis")
            lim = ax.get_xlim()
            ax.plot(lim, lim, color=COLORS[1], lw=0.8, ls="--")
        score = scores.loc[AXES[j]]
        ax.set(
            title=f"{NAMES[j]}   /   R² = {score.r2:.5f}", xlabel="Observed (mm)", ylabel="Predicted (mm)"
        )
    save(fig, folder, "forecast_fit")
    if (folder / "top20.csv").exists():
        attention_plot(net, folder)
    gap_plot(folder)


def window_plot(frame, folder):
    table = pd.read_csv(folder / "pooled.csv").sort_values("window")
    selected = json.loads((folder / "selected.json").read_text(encoding="utf8"))
    if not (frame.split.eq("validation").all() and table.split.eq("validation").all()):
        raise ValueError("Window sensitivity requires validation forecasts")
    errors = frame.pivot(index="window", columns="axis", values="mae_mm").loc[table.window]
    fig, panels = plt.subplots(2, 2, figsize=(10, 7))
    mae, fit, time, size = panels.flat
    for j, axis in enumerate(AXES):
        mae.plot(table.window, errors[axis], marker=("o", "s", "^")[j], color=COLORS[j], label=NAMES[j])
    mae.set(title="(a) Validation error", ylabel="MAE (mm)")
    mae.legend()
    fit.plot(table.window, table.r2, marker="o", color=COLORS[2])
    fit.set(title="(b) Validation fit", ylabel="R²")
    time.plot(table.window, table.hours, marker="o", color=COLORS[1])
    time.set(title="(c) Computational cost", ylabel="Training time (h)")
    parameters = table.parameters.to_numpy() / 1e6
    size.plot(table.window, parameters, marker="o", color=COLORS[0])
    size.fill_between(table.window.to_numpy(), parameters, alpha=0.12, color=COLORS[0])
    size.set(title="(d) Model complexity", ylabel="Trainable model parameters (million)", ylim=(0, None))
    for ax in panels.flat:
        ax.axvline(selected["window"], color="#aa3535", ls="--", lw=1)
        ax.set_xlabel("Input window length (days)")
    save(fig, folder, "cost")


def experiment_plots(job, folder):
    if job == "hpo":
        table = pd.read_csv(folder / "search_summary.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7, 3))
        for ax, key in zip(axes, ("validation_loss", "seconds")):
            ax.bar(table.method, table[key], color=COLORS)
            ax.set_ylabel(key.replace("_", " ").capitalize())
        save(fig, folder, "search")
        return
    frame = pd.read_csv(folder / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, metric, label in zip(axes, ("mae_mm", "rmse_mm", "r2"), ("MAE (mm)", "RMSE (mm)", "R²")):
        pivot = frame.pivot(index="scenario", columns="axis", values=metric)
        pivot = pivot.reindex(frame.scenario.unique())[list(AXES)]
        pivot.plot.bar(ax=ax, color=COLORS, width=0.8, legend=False)
        if ax is axes[0]:
            ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False)
        ax.set(ylabel=label, xlabel="")
        ax.tick_params(axis="x", rotation=35)
    save(fig, folder, "metrics")
    if job == "window":
        window_plot(frame, folder)
    if job == "k":
        table = pd.read_csv(folder / "pooled.csv")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for ax, key in zip(axes, ("seconds", "parameters")):
            ax.plot(table[job], table[key], marker="o", color=COLORS[0])
            ax.set(xlabel=job, ylabel=key.capitalize())
        save(fig, folder, "cost")
    if job == "loss":
        data = pd.read_csv(folder / "daily_network.csv", parse_dates=["date"])
        fig, axes = plt.subplots(3, 2, figsize=(11, 6), sharex=True)
        for (c, group), row in zip(data.groupby("axis", sort=False), axes):
            for ax, key in zip(row, ("mse", "direction")):
                ax.plot(group.date, group.reference, lw=0.9, color="#9299a4", label="Reference")
                ax.plot(group.date, group[key], lw=0.75, color=COLORS[0], label=key.upper())
                ax.set_ylabel(f"{c} (mm)")
                ax.legend()
        save(fig, folder, "daily_network")
    if job == "compare":
        labels = frame.scenario.unique()
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        arrays = [[], [], []]
        for label in labels:
            with np.load(folder / label / "test_predictions.npz") as f:
                errors = f["prediction_mm"] - f["observation_mm"]
            for j in range(3):
                values = errors[..., j].ravel()
                values = values[np.isfinite(values)]
                arrays[j].append(values)
        for j, values in enumerate(arrays):
            axes[0, j].boxplot(values, showfliers=False)
            samples = [v[:: max(1, len(v) // 15000)] for v in values]
            if all(len(v) > 1 and np.ptp(v) > 0 for v in samples):
                axes[1, j].violinplot(samples, showmedians=True)
            for ax in axes[:, j]:
                ax.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=25)
                ax.set_ylabel(NAMES[j] + " residual (mm)")
        save(fig, folder, "residuals")
