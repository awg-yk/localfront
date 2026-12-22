"""新しい検出の案(kanto_profile_events.py)で新しく入る事例から、無作為に N 事例をビューアに加える(目視の確認用)。
番号は 2001〜(日付順)、分類は newrule。前線ライン = 温度傾度 上位20%(しきい値は profile_runs と同じ)。黒い太線 = 50 km以上で風の差2 m/s以上。毎時のコマは make_viewer_data.py と同じ。
events.json の p = 事例の期間の中央値(k: 勝浦上空の南風、m: 熊谷上空の南風、s: 熊谷地上の南北風、no: profile_events.csv の番号)。等圧線は後で make_viewer_add_slp.py で加える。
使い方: python3 make_viewer_newrule.py <hourly.pkl> <stations.csv> <data> <viewer> [N=20] [乱数の種=0]"""
import sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import make_viewer_data as MV

if __name__ == '__main__':
    PK, SC, D, O = sys.argv[1:5]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 20; SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    h = np.load(f'{D}/nm_grad_hist.npz'); a, b = h['hist'], h['bins']; a = a.sum(0) if a.ndim > 1 else a; THR = float(b[np.searchsorted(np.cumsum(a) / a.sum(), .8)])
    E = pd.read_csv(f'{D}/profile_events.csv', parse_dates=['start', 'end']); Q = E[E.new].sample(N, random_state=SEED).sort_values('start').reset_index(drop=True); one = pd.Timedelta('1h')
    H = [pd.date_range(r.start - MV.PAD * one, r.end + MV.PAD * one, freq='h') for r in Q.itertuples()]; allh = sorted({t for x in H for t in x})
    with Pool(4, initializer=MV.init, initargs=(PK, SC, THR, THR)) as p: fr = dict(zip(allh, p.map(MV.frame, allh, chunksize=4)))
    WP = MV.load_wp(D, allh); M = json.load(open(f'{O}/events.json')); idx = {s['n']: i for i, s in enumerate(M['st'])}; M['events'] = [e for e in M['events'] if e.get('cls') != 'newrule']; nn = lambda v: None if pd.isna(v) else float(v)
    for i, r in enumerate(Q.itertuples()):
        frames = [dict(fr[t], v=None, fp=[], **{'in': int(r.start <= t <= r.end)}) for t in H[i]]; prof = {}
        for code, jp in MV.WPST:
            g = lambda c: [[int(round(WP.loc[(code, z, t)][c] * 10)) if (code, z, t) in WP.index else None for z in MV.WPH] for t in H[i]]
            U, V = g('u'), g('v')
            if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
        json.dump(MV.clean(dict(id=2001 + i, frames=frames, prof=prof or None, ph=MV.WPH)), open(f'{O}/ev_{2001 + i}.json', 'w'), separators=(',', ':'), allow_nan=False)
        M['events'].append(dict(id=2001 + i, start=f'{r.start:%Y-%m-%d %H:%M}', end=f'{r.end:%Y-%m-%d %H:%M}', dur=int(r.hours), cls='newrule', act=None, wp=int(bool(prof)), p=dict(k=nn(r.kat), m=nn(r.kum), s=nn(r.sfc), no=int(r.no))))
        print(2001 + i, f'{r.start:%Y-%m-%d %H}', r.hours, 'h 勝浦', r.kat, '熊谷上', r.kum, '地上', r.sfc, 'CAD' if r.cad else '', '黒線のある時刻', sum(any(l['ok'] for l in f['lines']) for f in frames if f['in']), sorted(prof))
    json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); print('しきい値', round(THR, 1), '新しい事例', int(E.new.sum()), 'から', N)
