"""「房総だけの線は除く」の決まりをなくすと加わる線が、坂畑(房総の丘の中、標高120 m)の1地点の冷え込みだけで出ているかを調べる(2026-12-23)。
房総だけの線がある時刻で、坂畑を抜いて補間し直し、同じ型の線(50 km以上)が残るかを数える。比較 = 普通の線がある時刻(今の事例中)で同じことをする。
使い方: PYTHONPATH=. python3 kanto_boso_rule_test.py <hourly.pkl> <stations.csv> <data> <trial data> <加わる事例の表 csv> <out.png>"""
import sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_middle_line as MD
from kanto_boso_old import is_boso







def one(a):
    t, ty, grp = a; o = []; full = MD.grids(t); L = [m for m in FL.lines(*full, MD.THR) if ty in m['ty']]; B = [m for m in L if is_boso(m['xy'])]; N = [m for m in L if not is_boso(m['xy'])]
    P = B if grp != '今の事例の普通の線' else N
    if not P or (grp != '今の事例の普通の線' and N): return None
    A = MD.A; d = A['坂畑']; A['坂畑'] = d.assign(**{c: np.nan for c in d.columns if d[c].dtype.kind == 'f'}); q = [m for m in FL.lines(*MD.grids(t), MD.THR) if ty in m['ty']]; A['坂畑'] = d
    T = {n: A[n].temp.get(t, np.nan) for n in ('坂畑', '牛久', '木更津', '茂原', '勝浦', '鴨川', '館山', '千葉')}; return dict(t=t, ty=ty, grp=grp, keep=bool(q), len=P[0]['len'], ny=P[0]['ny'], nx=P[0]['nx'], ff=P[0]['ff'], **T)


if __name__ == '__main__':
    MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); Z = pd.read_csv(sys.argv[5], parse_dates=['start', 'end']); h = lambda a, b: pd.date_range(a, b, freq='h')
    J = [(t, '南', '南で加わる事例の房総だけの線') for z in Z.itertuples() for t in h(z.start, z.end)] + [(t, '東', '東の房総だけの線(今の事例の前後6時間)') for e in X[X.ty.str.contains('東')].itertuples() for t in h(e.start - pd.Timedelta('6h'), e.end + pd.Timedelta('6h'))] + [(t, k, '今の事例の普通の線') for e in X.itertuples() for k in e.ty for t in h(e.start, e.end)][::6]
    with Pool(4) as p: R = pd.DataFrame([r for r in p.map(one, J, chunksize=10) if r]).drop_duplicates(['t', 'ty', 'grp'])
    g = R.groupby('grp'); q = g[['len', 'ff', 'nx', 'ny']].median().round(2); q['時刻'] = g.size(); q['坂畑を抜いても線が残る'] = g.keep.mean().round(2); print(q.to_string()); print(g[['坂畑', '牛久', '木更津', '茂原', '勝浦', '鴨川', '館山', '千葉']].mean().round(1).to_string())
    z = R[R.grp.str.startswith('南')]; print('事例ごとの割合'); print(pd.Series([z[(z.t >= e.start) & (z.t <= e.end)].keep.mean() for e in Z.itertuples()]).describe().round(2).to_dict())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.font_manager as fm
    plt.rcParams['font.family'] = [f.name for f in fm.fontManager.ttflist if 'CJK' in f.name or 'IPA' in f.name or 'Noto Sans JP' in f.name][:1] or ['sans-serif']; fig, ax = plt.subplots(2, 3, figsize=(15, 10)); s = z.iloc[np.linspace(0, len(z) - 1, 6).astype(int)]
    for a, r in zip(ax.flat, s.itertuples()):
        F, V, U = MD.grids(r.t); a.pcolormesh(K.GX, K.GY, F, cmap='coolwarm', shading='nearest'); a.contour(K.GX, K.GY, F, np.arange(-20, 30, 1), colors='.4', linewidths=.6); [a.plot(*m['xy'].T, 'k', lw=3) for m in FL.lines(F, V, U, MD.THR) if '南' in m['ty']]
        for n, (x, y) in zip(MD.names, MD.xy):
            d = MD.A[n].loc[r.t]; a.text(x, y, f'{d.temp:.1f}', fontsize=9, ha='center')
        a.set_xlim(-60, 90); a.set_ylim(-120, -10); a.set_aspect('equal'); a.set_title(f'{r.t:%Y-%m-%d %H時}  坂畑を抜くと線が{"残る" if r.keep else "消える"}', fontsize=11); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(sys.argv[6], dpi=70)
