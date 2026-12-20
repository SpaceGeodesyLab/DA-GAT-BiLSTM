import hashlib
import json

import numpy as np
import pandas as pd

from gnss.config import AXES, DATA_VERSION, DEFAULT_QC, END, FIRST, MJD0, TRAIN_END

from .quality import clean_component


def read_station(path):
    table = pd.read_csv(path, sep=r"\s+", header=None, skiprows=1, dtype={0: str})
    site = path.name.split(".")[0].upper()
    if table.shape[1] < 23 or not table[0].str.upper().eq(site).all():
        raise ValueError(f"{path} is not a single-station tenv3 file for {site}")
    d = table.iloc[:, 1:23].apply(pd.to_numeric, errors="coerce")
    dates = pd.to_datetime(d[3].where(d[3] % 1 == 0), unit="D", origin=MJD0, errors="coerce")
    keep = dates.notna() & ~dates.duplicated()
    d = d.loc[keep].set_index(dates[keep]).sort_index().replace([np.inf, -np.inf], np.nan)
    count = len(d)
    d = d.loc[FIRST:END]
    info = dict(station=site, distinct_dates=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if count < 200 or d.empty:
        return None, dict(info, status="insufficient_dates")
    # Keep the large coordinate offsets in double precision.
    y = pd.DataFrame({c: (d[j] + d[j + 1]) * 1000.0 for c, j in zip(AXES, (7, 9, 11))})
    y = y.reindex(pd.date_range(FIRST, d.index.max()))
    complete = y.dropna()
    span = len(complete) > 0 and complete.index[-1] >= complete.index[0] + pd.DateOffset(years=24)
    missing = 100.0 * (len(y) - len(complete)) / len(y)
    coords = d.loc[d.index < TRAIN_END, [20, 21, 22]].median()
    status = "short_span" if not span else "high_missing" if missing >= 10 else "main"
    info.update(
        days=len(y),
        last_day=str(y.index[-1].date()),
        missing_pct=missing,
        lat=coords[20],
        lon=(coords[21] + 180) % 360 - 180,
        height=coords[22],
        status=status,
    )
    if span and (not np.isfinite(coords).all() or abs(coords[20]) > 90):
        raise ValueError(f"Invalid training coordinates at {site}")
    return y, info


def prepare(source, folder, include_gaps=False, mode=DEFAULT_QC, main_subset=None):
    folder.mkdir(parents=True, exist_ok=True)
    rows, series, raw, steps, qc = [], {}, {}, {}, []
    raw_sd, clean_sd = {}, {}
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in (".txt", ".tenv3"))
    for n, path in enumerate(files, 1):
        frame, info = read_station(path)
        site = info["station"]
        if any(r["station"] == site for r in rows):
            raise ValueError(f"Duplicate file for {site}")
        rows.append(info)
        if info["status"] != "main" and not (include_gaps and info["status"] == "high_missing"):
            continue
        if main_subset is not None and info["status"] == "main" and site not in main_subset:
            continue
        out, original, jumps, variability = {}, {}, {}, {}
        for c in AXES:
            out[c], original[c], jumps[c], stats, variability[c] = clean_component(frame[c], mode)
            qc.append(dict(station=site, axis=c, **stats))
        series[site], raw[site] = pd.DataFrame(out), pd.DataFrame(original)
        steps[site] = pd.DataFrame(jumps, index=frame.index)
        raw_sd[site] = pd.DataFrame({c: variability[c]["raw"] for c in AXES})
        clean_sd[site] = pd.DataFrame({c: variability[c]["clean"] for c in AXES})
        if n % 10 == 0 or n == len(files):
            print(f"[QC] {n}/{len(files)} files processed", flush=True)
    if main_subset is not None:
        unknown = set(main_subset) - {r["station"] for r in rows if r["status"] == "main"}
        if unknown:
            raise ValueError(f"Ineligible main stations in gap subset: {sorted(unknown)}")
    pd.DataFrame(rows).to_csv(folder / "screening.csv", index=False)
    if not series:
        raise ValueError(f"No eligible tenv3 files in {source}")
    pd.DataFrame(qc).to_csv(folder / "quality.csv", index=False)
    sites = list(series)
    coords = pd.DataFrame(rows).set_index("station").loc[sites, ["lat", "lon", "height"]]
    dates = pd.date_range(FIRST, max(t.index[-1] for t in series.values()))

    def stack(data):
        return np.stack([data[s].reindex(dates).values for s in sites], axis=1).astype("f4")

    np.savez(
        folder / "daily.npz",
        dates=dates.values.astype("datetime64[D]"),
        sites=sites,
        coords=coords.values,
        obs=stack(series),
        raw=stack(raw),
        steps=stack(steps),
        raw_sd=stack(raw_sd),
        clean_sd=stack(clean_sd),
    )
    (folder / "version.json").write_text(
        json.dumps(dict(version=DATA_VERSION, qc=mode, gaps=include_gaps, main_subset=main_subset)),
        encoding="utf8",
    )
    print(f"[QC] Retained {len(sites)} stations on {len(dates)} calendar days")
