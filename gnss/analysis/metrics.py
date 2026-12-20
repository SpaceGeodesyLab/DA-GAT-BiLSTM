import numpy as np
import pandas as pd

from gnss.config import AXES, H, Split

from .exports import export_stations


def metrics(pred, target):
    valid = np.isfinite(pred) & np.isfinite(target)
    y = target[valid].astype("f8")
    e = pred[valid].astype("f8") - y
    result = dict(
        pairs=len(e),
        possible=valid.size,
        observed=int(np.isfinite(target).sum()),
        coverage_pct=100 * valid.mean() if valid.size else 0.0,
    )
    if not len(e):
        return dict(result, **dict.fromkeys(["mae_mm", "rmse_mm", "r2", "bias_mm", "std_mm"], np.nan))
    sst = ((y - y.mean()) ** 2).sum()
    return dict(
        result,
        mae_mm=np.abs(e).mean(),
        rmse_mm=np.sqrt(np.mean(e**2)),
        r2=1 - e.dot(e) / sst if sst > 0 else np.nan,
        bias_mm=e.mean(),
        std_mm=e.std(),
    )


def error_distribution(pred, obs):
    error = np.abs(pred.astype("f8") - obs.astype("f8"))
    paired = np.isfinite(error)
    values = error[paired]
    return dict(
        stations_with_pairs=int(paired.any(axis=(0, 2)).sum()),
        p95_abs_mm=np.percentile(values, 95) if values.size else np.nan,
        max_abs_mm=values.max() if values.size else np.nan,
        fraction_under_10mm=(values < 10).mean() if values.size else np.nan,
    )


def lag_report(folder, series):
    shifts = []
    for c in AXES:
        pred, obs = series[c + "_pred_mm"], series[c + "_obs_mm"]
        for lag in range(-10, 11):
            aligned = pd.concat([obs, pred.shift(lag, freq="D")], axis=1).dropna()
            corr = aligned.corr().iloc[0, 1] if len(aligned) > 2 else np.nan
            shifts.append(dict(axis=c, lag_days=lag, correlation=corr, pairs=len(aligned)))
    lags = pd.DataFrame(shifts)
    lags.to_csv(folder / "ELKO_lag.csv", index=False)
    return lags


def station_lags(folder, sites, dates, pred, y):
    i = sites.tolist().index("ELKO")
    series = pd.DataFrame(index=pd.DatetimeIndex(dates[:, 0], name="target_date"))
    for j, c in enumerate(AXES):
        series[c + "_obs_mm"], series[c + "_pred_mm"] = y[:, i, 0, j], pred[:, i, 0, j]
    series.to_csv(folder / "ELKO.csv")
    lags = lag_report(folder, series)
    summary = []
    for j, c in enumerate(AXES):
        values = lags[lags.axis == c].dropna(subset=["correlation"])
        peak = values.nlargest(1, "correlation")
        summary.append(
            dict(
                axis=c,
                peak_days=peak.lag_days.iloc[0] if len(peak) else np.nan,
                peak_r=peak.correlation.iloc[0] if len(peak) else np.nan,
                **metrics(pred[:, i, 0, j], y[:, i, 0, j]),
            )
        )
    pd.DataFrame(summary).to_csv(folder / "ELKO_summary.csv", index=False)


def summarize(net, folder, *, split=Split.TEST, export=False):
    with np.load(folder / split.filename) as f:
        if f["split"].item() != split.label or f["signature"].item() != net.signature:
            raise ValueError("Prediction split or dataset differs from the selected run")
        pred, y, sites = f["prediction_mm"], f["observation_mm"], f["sites"]
        base, dates = f["baseline_mm"], f["target_date"]
        origin, window = f["origin"], int(f["window"].item())
    start, stop = net.bounds[split.index : split.index + 2]
    if not np.array_equal(sites, net.sites):
        raise ValueError("Prediction station order differs from the input network")
    first_input = origin.min() - np.timedelta64(window - 1, "D")
    if first_input < net.dates[start] or dates.max() > net.dates[stop - 1]:
        raise ValueError("Forecast window extends outside the selected period")
    if not np.array_equal(dates, origin[:, None] + np.arange(1, H + 1)):
        raise ValueError("Target dates do not align with forecast origins")
    if export:
        export_stations(folder, sites, origin, dates, pred, y)
    rows, stations, leads = [], [], []
    for j, c in enumerate(AXES):
        for name, values in [("model", pred), ("datum_only", base)]:
            estimate, observed = values[..., j], y[..., j]

            # Compute pooled error metrics across all valid pairs.
            score = metrics(estimate, observed)
            score.update(error_distribution(estimate, observed))

            # Calculate R² separately for each station.
            station_r2 = []
            for i, site in enumerate(sites):
                site_score = metrics(
                    estimate[:, i, :],
                    observed[:, i, :]
                )

                if np.isfinite(site_score["r2"]):
                    station_r2.append(site_score["r2"])

                if name == "model":
                    stations.append(
                        dict(station=site, axis=c, **site_score)
                    )

            # Equally weighted mean of station-level R² values.
            score["r2"] = (
                float(np.mean(station_r2)) if station_r2 else np.nan
            )

            rows.append(dict(method=name, axis=c, **score))

        for h in range(H):
            leads.append(dict(lead=h + 1, axis=c, **metrics(pred[:, :, h, j], y[:, :, h, j])))
    if split is Split.TEST and "ELKO" in sites:
        station_lags(folder, sites, dates, pred, y)
    for name, records in [("metrics", rows), ("station_metrics", stations), ("lead_metrics", leads)]:
        pd.DataFrame(records).to_csv(folder / (name + ".csv"), index=False)
    return pd.DataFrame(rows).query("method == 'model'").copy()


def common_daily(folder):
    files = [folder / name / "test_predictions.npz" for name in ("mse", "direction")]
    with np.load(files[0]) as a, np.load(files[1]) as b:
        for key in ("sites", "target_date"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Loss comparison requires matching {key}")
        if not np.array_equal(a["observation_mm"], b["observation_mm"], equal_nan=True):
            raise ValueError("Loss comparison requires matching observations")
        arrays = [a["observation_mm"][:, :, 0], a["prediction_mm"][:, :, 0], b["prediction_mm"][:, :, 0]]
        dates = a["target_date"][:, 0]
    valid = np.isfinite(arrays).all(axis=0)
    counts = valid.sum(axis=1)
    rows = []
    for j, c in enumerate(AXES):
        row = pd.DataFrame(dict(date=dates, axis=c, n=counts[:, j]))
        for name, v in zip(("reference", "mse", "direction"), arrays):
            row[name] = np.where(valid[:, :, j], v[:, :, j], 0.0).sum(axis=1) / np.where(
                counts[:, j], counts[:, j], np.nan
            )
        rows.append(row)
    daily = pd.concat(rows, ignore_index=True)
    daily.to_csv(folder / "daily_network.csv", index=False)
    scores = [
        dict(axis=c, loss=loss, **metrics(group[loss].values, group.reference.values))
        for c, group in daily.groupby("axis")
        for loss in ("mse", "direction")
    ]
    table = pd.DataFrame(scores)
    table.to_csv(folder / "daily_metrics.csv", index=False)
    changes = table[table.loss == "direction"].set_index("axis").copy()
    ref = table[table.loss == "mse"].set_index("axis")
    for key in ["mae_mm", "rmse_mm"]:
        changes[key + "_reduction_pct"] = 100 * (1 - changes[key] / ref[key].replace(0, np.nan))
    changes["r2_gain_points"] = 100 * (changes.r2 - ref.r2)
    changes["r2_gain_pct"] = changes.r2_gain_points / ref.r2.abs().replace(0, np.nan)
    changes.to_csv(folder / "daily_changes.csv")
