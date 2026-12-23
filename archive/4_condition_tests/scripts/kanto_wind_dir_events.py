"""試し(2026-12-23): 風向のそろい方(暖気側・寒気側)が、局地前線の見分けに使えるか。事例ごとに、前線ラインの両側40 km 以内の地点の C(kanto_isotherm_wind_dir.py と同じ。地点どうしの風向の差の cos の平均)を時刻ごとに出して中央値をとり、人の判定と比べる。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_wind_dir_events.py <hourly.pkl> <stations.csv> <data> <event_exclusions.csv> <出力 csv>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line as FL, kanto_middle_line as MD
from kanto_line_weight_test import raw
from kanto_profile_events import is_boso
def C(U, V, g):
    s = np.hypot(U, V); g = g & (s > 0); n = g.sum()
    if n < 3: return np.nan
    x = np.c_[U[g], V[g]] / s[g][:, None]; return ((x.sum(0) ** 2).sum() - n) / n / (n - 1)
def one(z):
    e, t, ty = z; T, V0, U0 = raw(t); F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, V0, U0)); L = [m for m in FL.lines(F, V, U, MD.THR, types=ty) if not is_boso(m['xy'])]
    if not L: return e, t, np.nan, np.nan, np.nan, np.nan
    q = np.concatenate([m['xy'] for m in L]); w = np.concatenate([m['wn'] for m in L]); d, i = cKDTree(q).query(MD.xy); D = ((MD.xy - q[i]) * w[i]).sum(1); g = (d <= 40) & np.isfinite(U0); s = np.hypot(U0, V0); return e, t, C(U0, V0, g & (D > 5)), C(U0, V0, g & (D < -5)), np.nanmedian(s[g & (D > 5)]) if (g & (D > 5)).any() else np.nan, np.nanmedian(s[g & (D < -5)]) if (g & (D < -5)).any() else np.nan
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(sys.argv[4], parse_dates=['start', 'end']); H = [(e.event, t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::2]
    with Pool(2) as p: R = pd.DataFrame(p.map(one, H, chunksize=20), columns='event t Cw Cc sw sc'.split())
    g = R.groupby('event')[['Cw', 'Cc', 'sw', 'sc']].median(); X = X.set_index('event').join(g); X['dC'] = X.Cw - X.Cc; X.reset_index().round(3).to_csv(sys.argv[5], index=False)
    X['判定'] = np.where(X.excluded.notna(), '外した: ' + X.excluded.astype(str), np.where(X.label.notna(), '残した(確認済み)', '残した(未確認)')); print(X.groupby('判定')[['Cw', 'Cc', 'dC', 'sw', 'sc']].median().round(2).assign(n=X.groupby('判定').size()).to_string()); print(X[X.label.notna()][['ty', 'label', 'excluded', 'Cw', 'Cc', 'dC']].sort_values('Cw').round(2).to_string()); print('Cw の分布', X.Cw.quantile([0, .02, .05, .1, .25, .5]).round(2).to_dict()); print(X.sort_values('Cw').head(12)[['start', 'ty', 'label', 'Cw', 'Cc', 'sw']].round(2).to_string())
