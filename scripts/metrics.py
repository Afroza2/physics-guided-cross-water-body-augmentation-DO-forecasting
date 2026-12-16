"""Forecast skill metrics shared by the result scripts.

met(o, p) returns RMSE and MAE (mg/L), R2 (squared Pearson correlation), NSE and KGE for observed o and predicted p.
"""
import numpy as np

HS = [1, 3, 5, 7, 14]          # forecast horizons reported (days)
OHIO_NO_TRAIN = '3145483'      # Ohio station with no training-period DO; not scored


def met(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    e = p - o
    r = np.corrcoef(o, p)[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2)
    return dict(RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)), R2=r ** 2,
                NSE=1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2), KGE=kge)
