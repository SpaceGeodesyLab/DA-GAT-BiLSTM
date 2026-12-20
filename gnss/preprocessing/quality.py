import numpy as np
import pandas as pd

from gnss.config import LOCAL_DAYS, LOCAL_MIN_OBS, SD_DAYS, SD_MIN_OBS, TRAIN_END, VAL_END


def gross_steps(series):
    obs = series.dropna()
    values = obs.to_numpy()
    candidates = np.flatnonzero(np.abs(np.diff(values)) > 250.0) + 1
    offsets = pd.Series(0.0, index=series.index)
    last, onset = -1, 0
    for start in candidates:
        end = start + 4
        if start < 8 or end >= len(obs) or start <= last:
            continue
        if (obs.index[end] - obs.index[start]).days > 7:
            continue
        old = np.median(values[max(onset, start - 15) : start])
        block = values[start : end + 1]
        jump = np.median(block) - old
        if abs(jump) <= 250 or np.max(np.abs(block - old - jump)) > 0.2 * abs(jump):
            continue
        if last >= 0 and start - onset < 15:
            previous = offsets.loc[obs.index[last]]
            if abs(previous + jump) < 0.1 * abs(previous):
                jump = -previous
        offsets.loc[obs.index[end]] = jump
        last, onset = end, start
    return series - offsets.cumsum(), offsets.to_numpy()


def correct_steps(series, threshold, floor, width=5, blocked=None, source=None):
    previous = series.shift(width).rolling(15, min_periods=8).median()
    current = series.rolling(width, min_periods=width - 1).median()
    step = current - previous
    delta = series.diff()
    mad = (delta - delta.rolling(60, min_periods=12).median()).abs()
    noise = mad.shift(width).rolling(60, min_periods=15).median() * (1.4826 / np.sqrt(2))
    limit = (threshold * noise).clip(lower=floor)
    shock = series.ffill().diff().shift(width - 1) * np.sign(step)
    sustained = (series - previous) * np.sign(step) > limit * 0.65
    if source is not None:
        # Confirm residual shifts against the displacement series.
        sustained &= source.ffill().diff().shift(width - 1) * np.sign(step) > limit
    candidates = np.flatnonzero((step.abs() > limit) & sustained & (shock > limit * 1.55))
    offsets = np.zeros(len(series))
    last = -31
    for i in candidates:
        if blocked is not None and blocked[max(0, i - 30) : i + 1].any():
            continue
        if i - last > 30:
            offsets[i] = step.iloc[i]
            last = i
    return series - offsets.cumsum(), offsets


def iterative_steps(series, threshold, floor, blocked, width=5, source=None):
    corrected, offsets = series, np.zeros(len(series))
    for _ in range(8):
        corrected, update = correct_steps(
            corrected, threshold, floor, width, (blocked != 0) | (offsets != 0), source
        )
        if not update.any():
            break
        offsets += update
    return corrected, offsets


def rolling_variability(original, obs):
    if not original.index.equals(obs.index):
        raise ValueError("Raw and processed series must share the same daily index")
    days = (obs.index - obs.index[0]).days.to_numpy(dtype=float)
    train = (obs.index < TRAIN_END) & obs.notna().to_numpy()
    if train.sum() < 2:
        raise ValueError("Insufficient training observations to estimate a linear trend")
    slope, intercept = np.polyfit(days[train], obs.to_numpy()[train], 1)
    # Subtract the same training-period trend before comparing rolling variability.
    line = intercept + slope * days
    residuals = pd.DataFrame({"raw": original - line, "clean": obs - line})
    sd = residuals.rolling(SD_DAYS, min_periods=SD_MIN_OBS, center=False).std(ddof=1)
    sd = sd.mask(sd < 1e-9, 0.0)
    paired = sd.notna().all(axis=1)
    sd.loc[~paired] = np.nan
    raw_mean, clean_mean = sd["raw"].mean(), sd["clean"].mean()
    stats = dict(
        sd_window_days=SD_DAYS,
        sd_min_obs=SD_MIN_OBS,
        sd_paired_windows=int(paired.sum()),
        sd_slope_mm_day=slope,
        sd_intercept_mm=intercept,
        raw_std_mm=raw_mean,
        clean_std_mm=clean_mean,
        std_drop_pct=100 * (1 - clean_mean / raw_mean) if raw_mean > 0 else np.nan,
    )
    return sd, stats


def clean_component(series, mode):
    leveled, gross = gross_steps(series)
    first, a = iterative_steps(leveled, 3.5, 5.0, blocked=gross)
    a += gross
    baseline = first.rolling(365, min_periods=60).median()
    _, b = iterative_steps(first - baseline, 3.0, 3.0, width=15, blocked=a, source=first)
    corrected = first - b.cumsum()
    train = series.index < TRAIN_END
    trend = np.zeros(len(series))
    if mode == "local":
        # Exclude the current sample and all future samples from the local reference.
        trend = corrected.shift(1).rolling(LOCAL_DAYS, min_periods=LOCAL_MIN_OBS).median().values
    elif mode == "detrended":
        t = np.arange(len(series))
        fit = train & corrected.notna().values
        trend = np.polyval(np.polyfit(t[fit], corrected.values[fit], 1), t)
    elif mode != "displacement":
        raise ValueError(mode)
    tested = corrected - trend
    if tested[train].count() < 2:
        raise ValueError("Insufficient training residuals for the IQR limits")
    q1, q3 = tested[train].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    tol = 8 * np.finfo(float).eps * max(1.0, corrected[train].abs().max())
    valid = tested.between(low - tol, high + tol)
    # Retain observations without enough history for a local reference.
    untested = corrected.notna() & np.isnan(trend)
    valid |= untested
    center = corrected[train & valid].mean()
    if not np.isfinite(center) or (train & valid).sum() < 200:
        raise ValueError("Insufficient training observations for quality control")
    obs = (corrected - center).where(valid)
    original = series - center
    sd, sd_stats = rolling_variability(original, obs)
    stats = dict(
        center_mm=center,
        iqr_mode=mode,
        low_mm=low,
        high_mm=high,
        trend_start_mm=trend[0],
        trend_rate_mm_day=trend[1] - trend[0],
        steps=np.count_nonzero(a),
        residual_steps=np.count_nonzero(b),
        untested=int(untested.sum()),
        outliers=int((~valid & series.notna()).sum()),
        **sd_stats,
    )
    for split, mask in (
        ("train", train),
        ("validation", ~train & (series.index < VAL_END)),
        ("test", series.index >= VAL_END),
    ):
        stats[f"{split}_raw_obs"] = original[mask].count()
        stats[f"{split}_clean_obs"] = obs[mask].count()
    return obs, original, a + b, stats, sd
