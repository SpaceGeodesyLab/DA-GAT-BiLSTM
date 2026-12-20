import gzip

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gnss.config import GEO, K_VALUES, Config
from gnss.models.graph import Graph


def edge_frame(graph, sites):
    return pd.DataFrame(
        dict(
            source=sites[graph.source],
            target=sites[graph.target],
            km=graph.distance,
            inverse_km=graph.weight,
        )
    )


def graph_report(net, folder, k=Config.k):
    graph = Graph(net.coords, k)
    edge_frame(graph, net.sites).to_csv(folder / "graph.csv", index=False)
    rows = [Graph(net.coords, k).stats() for k in K_VALUES]
    pd.DataFrame(rows).to_csv(folder / "connectivity.csv", index=False)
    values = dict(station=net.sites)
    scores = []
    for i, c in enumerate("ENU"):
        # Compute the spatial reference over the final training month.
        end = net.bounds[1]
        ref = pd.DataFrame(net.obs[:end, :, i]).rolling(30, min_periods=1).mean().ffill().iloc[-1].values
        z = (ref - ref.mean()) / max(ref.std(), 1e-10)
        values[c] = z
        values[c + "_lag"] = graph.W @ z * graph.n / max(graph.W.sum(), 1e-12)
        scores.append(dict(axis=c, moran_i=graph.moran(ref)))
    pd.DataFrame(scores).to_csv(folder / "moran.csv", index=False)
    pd.DataFrame(values).to_csv(folder / "spatial_lag.csv", index=False)


def plates(coords, path):
    import shapely
    from pyproj import Transformer

    codes = np.full(len(coords), "", dtype="U10")
    for block in path.read_text(encoding="utf8").split("> ")[1:]:
        code, *lines = block.strip().splitlines()
        lon, lat = np.loadtxt(lines).T
        # Project each plate boundary onto its local stereographic plane.
        center = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(lon)))))
        crs = f"+proj=stere +lat_0={lat.mean()} +lon_0={center} +datum=WGS84"
        project = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
        polygon = shapely.Polygon(zip(*project(lon, lat))).buffer(0)
        mask = shapely.contains_xy(polygon, *project(coords[:, 1], coords[:, 0]))
        codes[mask] = code
    return codes


def region_report(net, folder, geo=GEO):
    meta = (
        pd.read_csv(net.folder / "screening.csv", dtype={"station": str})
        .set_index("station")
        .loc[net.sites]
    )
    x, y = meta.lon, meta.lat
    meta["region"] = np.select(
        [
            x.between(-125, -114) & y.between(32, 42),
            x.between(10, 32) & y.between(55, 72),
            x.between(112, 155) & y.between(-40, -10),
        ],
        ["Western USA", "Fennoscandia", "Mainland Australia"],
        default="",
    )
    if (geo / "regions.csv").exists():
        group = pd.read_csv(geo / "regions.csv", dtype={"station": str}).set_index("station")
        meta["region"] = group.region.reindex(meta.index).fillna("")
    path = geo / "GSRM_plate_outlines.gmt"
    if path.exists():
        meta["plate"] = plates(net.coords, path)
        meta["setting"] = np.where(meta.plate == "", "Deforming zones", "Rigid plates")
    else:
        meta["setting"] = ""
        print("[Region] GSRM outlines unavailable")
    meta.to_csv(folder / "station_groups.csv")
    data = pd.read_csv(folder / "station_metrics.csv", dtype={"station": str}).join(meta, on="station")
    data.to_csv(folder / "missingness.csv", index=False)
    groups = [("Overall", data)]
    for name in ("setting", "region"):
        groups.extend((key, group) for key, group in data.groupby(name) if key)
    rows = []
    for label, df in groups:
        for c, group in df.groupby("axis", sort=False):
            values = group.mae_mm.dropna()
            rows.append(
                dict(
                    group=label,
                    axis=c,
                    n=len(group),
                    scored=len(values),
                    median_mm=values.median(),
                    q25_mm=values.quantile(0.25),
                    q75_mm=values.quantile(0.75),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "regional_mae.csv", index=False)


def fault_distance(edges, path):
    import shapely
    from pyproj import Transformer

    with gzip.open(path, "rt", encoding="utf8") as f:
        geometries = shapely.from_geojson(np.fromiter(f, dtype=object))
    project = Transformer.from_crs(4326, 3310, always_xy=True).transform

    def project_xy(xy):
        return np.column_stack(project(*xy.T))

    traces = shapely.transform(geometries, project_xy)
    midpoints = shapely.points(
        *project((edges.src_lon + edges.dst_lon) / 2, (edges.src_lat + edges.dst_lat) / 2)
    )
    tree = shapely.STRtree(traces)
    return shapely.distance(midpoints, traces[tree.nearest(midpoints)]) / 1000.0


def attention_report(net, folder, geo=GEO):
    edges = pd.read_csv(folder / "attention.csv", dtype={"source": str, "target": str})
    meta = pd.DataFrame(net.coords[:, :2], columns=["lat", "lon"], index=net.sites)
    for node, prefix in [("source", "src_"), ("target", "dst_")]:
        edges = edges.join(meta.add_prefix(prefix), on=node)
    region = meta.index[meta.lon.between(-125, -114) & meta.lat.between(32, 42)]
    subset = (
        edges[edges.source.isin(region) & edges.target.isin(region) & (edges.source != edges.target)]
        .sort_values("attention", ascending=False)
        .copy()
    )
    if subset.empty:
        print("[Attention] No regional edges available")
        return
    threshold = subset.attention.quantile(0.8)
    subset["top20"] = subset.attention >= threshold
    summary = dict(n=len(subset), threshold=threshold, max_attention=subset.attention.max())
    faults = geo / "faults.jsonl.gz"
    if faults.exists():
        subset["fault_km"] = fault_distance(subset, faults)
        if len(subset) > 2 and subset.attention.nunique() > 1 and subset.fault_km.nunique() > 1:
            rho, p = spearmanr(subset.attention, subset.fault_km)
            summary.update(spearman_rho=rho, p_value=p)
    subset.insert(0, "rank", np.arange(1, len(subset) + 1))
    subset.to_csv(folder / "san_andreas.csv", index=False)
    subset[subset.top20].to_csv(folder / "top20.csv", index=False)
    pd.DataFrame([summary]).to_csv(folder / "attention_summary.csv", index=False)
