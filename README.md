# DA-GAT-BiLSTM | Seven-day GNSS displacement forecasting

## Execution

Python 3.9.13 · PyTorch 2.0.0 · CUDA 11.8 or CPU

```bash
python -m pip install -r requirements.txt
python run.py all
```

| Stage | Operation |
| --- | --- |
| `prepare` → `features` | Screen stations, clean daily observations, build features and construct the graph |
| `window` → `k` | Select history by mean component MAE and neighbor count by pooled RMSE with MAE as a tiebreaker, both on validation data |
| `main` | Train DA-GAT-BiLSTM, predict seven days, evaluate and render figures |
| `loss` → `ablation` → `compare` | Independently tune MSE and Direction Loss, run component ablations and compare models |
| `hpo` → `gaps` | Compare grid, random and TPE searches, then assess stations with high missingness when available |

Use `python run.py main` for preprocessing through main-model evaluation. Defaults are a 60-day history and 10 neighbors. Add `--reselect` to `all` to apply validation selections. `--tune-main` enables TPE before main training.

`evaluate` uses the saved checkpoint. `report` uses saved predictions. `--export` writes one CSV per station in `station_forecasts.zip`.

## Input data

| Path | Structure and use |
| --- | --- |
| `data/raw/<SITE>.txt` | 100 IGS14 station files in tenv3 format. One header, 23 whitespace-separated fields per record. The station code matches the filename stem. |
| `data/geo/GSRM_plate_outlines.gmt` | Plate boundary polygons for tectonic grouping |
| `data/geo/faults.jsonl.gz` | Compressed fault geometries for edge-to-fault distances |
| `data/geo/land110.npz` | Land polygon vertices and offsets for the network map |
| `data/geo/sources.json` | Plate and fault data sources and query parameters |

| tenv3 columns, one-based | Field | Transformation |
| --- | --- | --- |
| 1, 4 | Station code, Modified Julian Date | Daily calendar index |
| 8–9, 10–11, 12–13 | East, north, up | Sum each pair in meters and multiply by 1,000 |
| 21–23 | Latitude, longitude, height | Training-period medians in degrees, degrees and meters |

The main network requires at least 200 distinct dates, a 24-year span and less than 10% missing days. For `gaps`, point `--input` to a directory containing the main stations and additional eligible stations with at least 10% missing days. The bundled 100 stations all belong to the main network.

| Training | Validation | Test |
| --- | --- | --- |
| 2000-01-01 to 2014-12-31 | 2015-01-01 to 2019-12-31 | 2020-01-01 to 2024-08-24 for the bundled data, capped at 2024.7 |

## Source files

| File | Core method |
| --- | --- |
| `run.py`, `gnss/cli.py`, `gnss/pipeline.py` | Stage selection, input tracking, workflow execution |
| `gnss/config.py` | Time boundaries, model parameters and experiment settings |
| `gnss/preprocessing/stations.py` | tenv3 parsing, station screening and daily alignment |
| `gnss/preprocessing/quality.py` | Iterative offset correction, local residual IQR filtering and rolling variability |
| `gnss/preprocessing/features.py` | Annual and semiannual harmonics, trailing statistics and training-period scaling |
| `gnss/preprocessing/windows.py` | Split-specific windows, bounded interpolation for gaps up to 30 days, availability masks and reference levels |
| `gnss/models/graph.py` | Directed haversine k-nearest neighbors, 3,000 km cutoff, inverse-distance weights and Moran’s I |
| `gnss/models/network.py` | Lag-specific projection, GATv2, BiLSTM, temporal attention and gated cross-component fusion |
| `gnss/models/losses.py` | Masked MSE and adaptive directional Huber loss with velocity, drift, covariance and smoothness terms |
| `gnss/models/varima.py` | Ridge-regularized VARIMA(3,1,0) and recursive forecasting |
| `gnss/training/engine.py` | Microbatch accumulation, AdamW, cosine warm restarts and validation-based early stopping |
| `gnss/training/checkpoints.py` | Epoch history, best checkpoint and model restoration |
| `gnss/training/prediction.py` | Multi-step predictions, attention aggregation and next-week forecasts |
| `gnss/experiments/forecasting.py` | Neural and VARIMA forecast execution |
| `gnss/experiments/tuning.py` | Optuna grid, random and TPE searches on validation loss |
| `gnss/experiments/studies.py` | Validation selection, loss comparison, ablations and benchmarking against VARIMA, GCN-LSTM and GAT-Transformer |
| `gnss/analysis/metrics.py` | Paired MAE, RMSE, R², bias, coverage, ELKO lag correlations and matched daily network means |
| `gnss/analysis/spatial.py` | Graph connectivity, spatial lag, regional errors and attention–fault distance correlation |
| `gnss/analysis/figures.py`, `gnss/analysis/exports.py` | Research figures and station-level forecast tables |

## Outputs

Default root `data/results/local/`. Axis order is east, north, up. Displacements and errors are in millimeters.

| Path | Contents |
| --- | --- |
| `cache/` | `screening.csv`, `quality.csv`, `daily.npz`, `features.npy`, `features.json`, `transform.npz` and graph tables |
| `main/` | `history.csv`, `training.json`, `best.pt`, `test_predictions.npz`, `next_week.csv`, component, station and lead metrics, attention tables and figures |
| `window/`, `k/` | Candidate `validation_predictions.npz` files, `comparison.csv`, `pooled.csv` and `selected.json` |
| `loss/`, `ablation/`, `compare/` | Per-model test predictions, metrics and comparison figures |
| `hpo/`, `gaps/` | Search trials and summaries, station inventory and eligible extension results |

Daily features have shape `[day, station, 73]`. Input windows have shape `[batch, station, history, 73]`. Prediction archives store `sites`, `origin`, `target_date` and aligned `prediction_mm`, `observation_mm`, `baseline_mm` arrays of shape `[origin, station, 7, 3]`. Missing values use `NaN`.
