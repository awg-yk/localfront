"""事例ビューアに「暖かい側が東風・西風の見逃し候補」の事例を1つ加える(kanto_ew_warm.py の確認用)。

事例: ew_warm_events.csv の見逃し候補(今の条件の事例と重ならないもの)。
  既定は一番長い 2021-12-01 19時〜12-02 00時(暖かい側が西風、冷たい側が北風)。
線の条件: 温度傾度が上位5%(21.6 ℃/100 km)以上で50 km以上続く線を ok=1(太い黒線)にする。風の差は見ない。
  海岸まで延ばした線(iso)も、風の差を見ずに同じ線から作る。そのほかは make_viewer_data.py と同じ。
事例の番号は既定 901 番(7番目の引数で変えられる)、分類は既定 ewwarm(8番目の引数で変えられる。CAD の候補は cad)。events.json に追記し、ev_<番号>.json を書く(同じ番号は1つだけ)。
使い方: python3 make_viewer_ewwarm.py <hourly.pkl> <stations.csv> <data> <viewer> [開始 終了 [番号 [分類]]]
"""
import sys, json
import numpy as np, pandas as pd
import kanto_grid as K
import make_viewer_data as MV
from kanto_extend import extend

PK, SC, D, O = sys.argv[1:5]
T0, T1 = (pd.Timestamp(sys.argv[5]), pd.Timestamp(sys.argv[6])) if len(sys.argv) > 6 else (pd.Timestamp('2021-12-01 19:00'), pd.Timestamp('2021-12-02 00:00'))
EID = int(sys.argv[7]) if len(sys.argv) > 7 else 901
CLS = sys.argv[8] if len(sys.argv) > 8 else 'ewwarm'   # 分類(ewwarm = 東風・西風の見逃し候補、cad = CAD の候補)
THR = float(np.load(f'{D}/nm_runs.npz')['thrs'][1]); THRW = float(np.load(f'{D}/nm_runs.npz')['thrs'][0])
MV.init(PK, SC, THR, THRW)
P = lambda p: [[round(a, 3), round(b, 3)] for a, b in zip(p[::2, 0] / K.KX + 140, p[::2, 1] / K.KY + 36)] + [[round(p[-1, 0] / K.KX + 140, 3), round(p[-1, 1] / K.KY + 36, 3)]]


def frame(t):
    A, names, xy, mask = MV.A, MV.names, MV.xy, MV.mask
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names]); Vs = -ws * np.cos(np.radians(wd)); Vs[ws == 0] = 0.0
    F = K.interp(xy, T, mask); G, TFP, nx, ny = K.gradients(F); V = K.interp(xy, Vs, mask)
    lines = [dict(ok=int(r['len_km'] >= 50), len=round(r['len_km']), dv=round(r['dv'], 1), G=round(r['G_mean']), p=P(r['xy']))
             for r in K.front_runs(G, TFP, nx, ny, V, THR, 20)]
    weak = [P(r['xy']) for r in K.front_runs(G, TFP, nx, ny, V, THRW, 20)]
    iso = []
    for r in K.front_runs(G, TFP, nx, ny, V, THR, 50):
        q_ = extend(F, G, r)
        if q_ is not None and len(q_) >= 2: iso.append(P(q_))
    q = lambda a, s=10: [None if not np.isfinite(v) else int(round(v * s)) for v in a]
    return dict(t=t.strftime('%Y-%m-%d %H:%M'), g=q(F[mask]), T=q(T), ws=q(ws), wd=[None if not np.isfinite(v) else int(v) for v in wd],
                lines=lines, weak=weak, iso=iso)


hrs = pd.date_range(T0 - pd.Timedelta(f'{MV.PAD}h'), T1 + pd.Timedelta(f'{MV.PAD}h'), freq='h')
frames = []
for t in hrs:
    f = frame(t); f['in'] = int(T0 <= t <= T1); f['v'] = None; f['fp'] = []; frames.append(f)
WP = MV.load_wp(D, list(hrs)); idx = {n: i for i, n in enumerate(MV.names)}; prof = None
if WP is not None:
    prof = {}
    for code, jp in MV.WPST:
        U, Vv = [], []
        for t in hrs:
            u_, v_ = [], []
            for h in MV.WPH:
                try: r = WP.loc[(code, h, t)]; u_.append(int(round(r.u * 10))); v_.append(int(round(r.v * 10)))
                except KeyError: u_.append(None); v_.append(None)
            U.append(u_); Vv.append(v_)
        if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=Vv)
    prof = prof or None
json.dump(MV.clean(dict(id=EID, frames=frames, prof=prof, ph=MV.WPH)), open(f'{O}/ev_{EID}.json', 'w'), separators=(',', ':'), allow_nan=False)
meta = json.load(open(f'{O}/events.json'))
meta['events'] = [e for e in meta['events'] if e['id'] != EID] + [dict(id=EID, start=T0.strftime('%Y-%m-%d %H:%M'), end=T1.strftime('%Y-%m-%d %H:%M'),
                  dur=int((T1 - T0) / pd.Timedelta('1h')) + 1, cls=CLS, act=None, wp=int(prof is not None))]
meta['thr_ewwarm'] = round(THR, 1)
json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print('時刻', len(hrs), '黒線のある時刻', sum(any(l['ok'] for l in f['lines']) for f in frames), '上空の風', prof is not None)
for f in frames: print(f['t'], f['in'], [(l['len'], l['dv'], l['G']) for l in f['lines'] if l['ok']])
