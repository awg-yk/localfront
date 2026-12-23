"""試し(2026-12-23): 各指標の強いところ(その時刻の上位10%の格子)のうち、前線の近く(今の前線ラインか真ん中の等温線から15 km 以内)にある割合。段で使う指標は、暖気側へ増える傾きの大きさでみる。「でたらめ」= 前線の近くの格子の割合。あわせて、前線ラインの上の前線形成の値を、事例ごとの中央値にして人の判定と比べる。
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_wind_index_focus.py <hourly.pkl> <stations.csv> <data> <data/trial> <間引き>"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_middle_line as MD, kanto_wind_index_test as W
def one(z):
    e, t, ty = z; r = W.sections(t, ty)
    if r is None: return None
    F, S, P, J, ty, m, T0 = r; Z = W.fields(F, S, ty); Z = [np.hypot(*W.gr(z)) if k == '段' else z for z, k in zip(Z, W.KIND)][1:]; c = P[:, 12]; d = cKDTree(np.r_[m['xy'], c[np.isfinite(c).all(1)]]).query(np.c_[K.GX.ravel(), K.GY.ravel()])[0].reshape(K.GX.shape); ok = np.all([np.isfinite(z) for z in Z], 0); near = d <= 15; fz = W.fi(Z[-1])(m['xy'][:, ::-1]) * 100
    return (e, ty, near[ok].mean(), *(near[ok & (z >= np.quantile(z[ok], .9))].mean() for z in Z), np.nanmedian(fz), np.nanmean(fz > 0))
if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/event_exclusions.csv', parse_dates=['start', 'end']); H = [(e.event, t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::int(sys.argv[5])]
    with Pool(4) as p: R = pd.DataFrame([r for r in p.imap(one, H, chunksize=8) if r], columns=['event', 'ty', 'でたらめ', *W.IDX[1:], '前線形成の値', '正の割合'])
    q = ['でたらめ', *W.IDX[1:]]; print(len(R), '時刻'); print((R.groupby('ty')[q].mean().T * 100).assign(全部=R[q].mean() * 100).round(0).to_string()); print('前線ラインの上の前線形成 [℃/100km/時]', R['前線形成の値'].quantile([.05, .1, .25, .5, .75, .9]).round(2).to_dict())
    g = R.groupby('event')[['前線形成の値', '正の割合']].median(); X = X.set_index('event').join(g); X['判定'] = np.where(X.excluded.notna(), X.excluded, np.where(X.label.notna(), '残した(確認済み)', '残した(未確認)')); print(X.groupby('判定')['前線形成の値'].describe()[['count', 'min', '25%', '50%', '75%', 'max']].round(2).to_string()); print(X[X.excluded.isna() & (X['前線形成の値'] < .3)][['ty', 'label', '前線形成の値']].sort_values('前線形成の値').round(2).to_string())
