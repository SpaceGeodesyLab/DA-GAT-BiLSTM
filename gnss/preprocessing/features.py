import json

import numpy as np
import pandas as pd

from gnss.config import AXES, GAP, H, TRAIN_END


def design(days):
    t = days / 365.2425
    return np.column_stack(
        [
            np.ones(len(t)),
            t,
            np.sin(2 * np.pi * t),
            np.cos(2 * np.pi * t),
            np.sin(4 * np.pi * t),
            np.cos(4 * np.pi * t),
        ]
    )


def past_slope(y, width):
    t = pd.Series(np.arange(len(y)), index=y.index).where(y.notna())

    def mean(z):
        return z.rolling(width, min_periods=5).mean()

    return (mean(t * y) - mean(t) * mean(y)) / (mean(t * t) - mean(t) ** 2)


def station_features(obs, coords, train_end):
    days = np.arange(len(obs))
    basis = design(days)
    all_basis = design(np.arange(len(obs) + H))
    coefficients, features, anchors, ages = [], {}, [], []
    for j, c in enumerate(AXES):
        y = pd.Series(obs[:, j].astype("f8"))
        fit = (days < train_end) & y.notna().values
        coef = np.linalg.lstsq(basis[fit], y.values[fit], rcond=None)[0]
        coefficients.append(coef)
        seasonal = np.einsum("ij,j->i", all_basis, coef)
        innovation = y - seasonal[: len(y)]
        # Estimate the local datum from trailing harmonic residuals.
        loc = innovation.rolling(7, min_periods=1).median().ffill()
        anchors.append((loc + seasonal[: len(y)]).values)
        age = days - pd.Series(days).where(y.notna()).ffill().fillna(-10000)
        ages.append(age.values)
        features[c + "_obs"] = y
        features[c + "_age"] = age.clip(upper=GAP + 1)
        features[c + "_valid"] = y.notna().astype(float)
        features[c + "_innovation"] = innovation - loc
        features[c + "_velocity"] = y.diff()
        features[c + "_acceleration"] = y.diff().diff()
        features[c + "_harmonic"] = seasonal[: len(y)] - basis[:, :2] @ coef[:2]
        for w in (7, 30, 60, 365):
            roll = y.rolling(w, min_periods=max(3, w // 20))
            features[f"{c}_mean_{w}"] = roll.mean()
            features[f"{c}_std_{w}"] = roll.std()
            features[f"{c}_iqr_{w}"] = roll.quantile(0.75) - roll.quantile(0.25)
            if w > 7:
                features[f"{c}_slope_{w}"] = past_slope(y, w)
    for k, name in enumerate(("annual_sin", "annual_cos", "semiannual_sin", "semiannual_cos"), 2):
        features[name] = basis[:, k]
    for name, value in zip(("latitude", "longitude", "height"), coords):
        features[name] = np.full(len(days), value)
    frame = pd.DataFrame(features)
    ref = frame.iloc[:train_end]
    mean = ref.mean().fillna(0)
    sd = ref.std().fillna(1).mask(lambda z: z < 1e-8, 1)
    for name in ("latitude", "longitude", "height"):
        mean[name], sd[name] = 0.0, {"latitude": 90.0, "longitude": 180.0, "height": 1000.0}[name]
    x = ((frame - mean) / sd).clip(-10, 10).fillna(0)
    return (x, np.array(anchors).T, np.array(ages).T, np.array(coefficients), mean, sd)


def build_features(folder):
    with np.load(folder / "daily.npz") as data:
        obs, coords, sites = data["obs"], data["coords"], data["sites"]
        cut = np.searchsorted(data["dates"], TRAIN_END.to_datetime64())
    results = []
    for i in range(len(sites)):
        frame, *meta = station_features(obs[:, i], coords[i], cut)
        if i == 0:
            names = frame.columns.tolist()
            shape = (*obs.shape[:2], len(names))
            x = np.lib.format.open_memmap(folder / "features.npy", "w+", "f4", shape=shape)
        x[:, i] = frame.to_numpy(dtype="f4")
        results.append(meta)
        if (i + 1) % 20 == 0:
            print(f"[Features] {i + 1}/{len(sites)} stations", flush=True)
    x.flush()
    anchors, ages, coef, mean, std = [np.stack(v) for v in zip(*results)]
    np.savez(
        folder / "transform.npz",
        names=names,
        mean=mean,
        std=std,
        coef=coef,
        anchor=anchors.transpose(1, 0, 2).astype("f4"),
        age=ages.transpose(1, 0, 2).astype("i4"),
    )
    (folder / "features.json").write_text(json.dumps(names, indent=2), encoding="utf8")
    print(f"[Features] Daily feature tensor {shape}")
