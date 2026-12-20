from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from gnss.config import AXES, H


def export_stations(folder, stations, origin, dates, pred, target):
    with ZipFile(folder / "station_forecasts.zip", "w", compression=ZIP_DEFLATED) as archive:
        frame = pd.DataFrame(
            dict(
                origin=np.repeat(origin, H),
                target_date=dates.flatten(),
                lead=np.tile(np.arange(1, H + 1), len(origin)),
            )
        )
        for i, station in enumerate(stations):
            for j, c in enumerate(AXES):
                obs = target[:, i, :, j].flatten()
                est = pred[:, i, :, j].flatten()
                frame[f"{c}_obs_mm"] = obs
                frame[f"{c}_pred_mm"] = est
                frame[f"{c}_error_mm"] = est - obs
            archive.writestr(f"{station}.csv", frame.to_csv(index=False, float_format="%.6f"))
