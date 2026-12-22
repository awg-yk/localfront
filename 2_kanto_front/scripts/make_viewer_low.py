"""試行のビューア(viewer_low/): 温度傾度の上位40%(8.3 ℃/100 km)・長さ50 km・風の差2 m/s・6時間の事例(16冬、11〜3月)。

今の226事例(上位5%)との違いを目で確かめるためのもの。夜間冷却を除く条件は入れていない。
各事例に、今の226事例と重なるか(fr)、論文の方法の CAD 85事例と重なるか(cadp)、事例の間の関東60地点の平均風速の平均(mw)を付ける。
前線ラインは上位40%以上で20 km以上の線(条件を満たす線が太い黒線)。速度(v)は入れない。
毎時のコマの作り方は make_viewer_data.py と同じ(frame)。等圧線は後で make_viewer_add_slp.py で加える。
見本: 763事例のうち、今の226事例と重ならない「新しく増えた事例」から N 事例(既定 50)を乱数(seed 0)で選んで入れる。
  番号は763事例の通し番号のまま。763事例すべての一覧は <data>/lowthr_events_p40.csv に書く。
使い方: python3 make_viewer_low.py <hourly.pkl> <stations.csv> <data> <出力フォルダ> <地理院タイルのキャッシュ> [N]
"""
import sys, os, json, shutil
import numpy as np, pandas as pd
from multiprocessing import Pool
import make_viewer_data as MV
from kanto_grid_cells import event_spans

PAD = 3
if __name__ == '__main__':
    PK, SC, D, O, CACHE = sys.argv[1:6]; os.makedirs(O, exist_ok=True)
    R = np.load(f'{D}/nm_runs_low.npz'); THR = float(R['thrs'][0])
    MV.init(PK, SC, THR, THR)
    for f in ('map.jpg', 'map_relief.jpg'): shutil.copy(f'{os.path.dirname(os.path.abspath(__file__))}/../viewer/{f}', f'{O}/{f}')
    base = json.load(open(f'{os.path.dirname(os.path.abspath(__file__))}/../viewer/events.json'))
    meta = {k: base[k] for k in ('zoom', 'tx0', 'ty0', 'w', 'h', 'lon', 'lat', 'cells', 'st')}; meta['thr'] = round(THR, 1)
    # 事例
    X = pd.DataFrame({c: R[c] for c in ['t', 'k', 'len', 'dv', 'de']}); X['t'] = pd.to_datetime(X.t.astype('int64'))
    X = X[(X.k == 0) & (X.len >= 50) & ((X.dv >= 2) | (X.de >= 2))]
    IDX = pd.date_range('2009-11-01 01:00', '2025-04-01 00:00', freq='h')
    f = pd.Series(IDX.isin(X.t.unique()) & IDX.month.isin([11, 12, 1, 2, 3]), index=IDX)
    E = pd.DataFrame(event_spans(f, 6, 1), columns=['s', 'e'])
    B = pd.read_csv(f'{D}/nm_events_base.csv', parse_dates=['start', 'end'])
    C = pd.read_csv(f'{D}/cad_ohara_events.csv', parse_dates=['start', 'end'])
    mws = pd.DataFrame({n: MV.A[n].ws.reindex(IDX) for n in MV.names}).mean(axis=1)
    events, jobs = [], []
    for i, r in enumerate(E.itertuples(), 1):
        fr = [int(j) for j in B.index[(B.start <= r.e) & (B.end >= r.s)]]
        cp = [int(1001 + j) for j in C.index[(C.start <= r.e) & (C.end >= r.s)]]
        events.append(dict(id=i, start=r.s.strftime('%Y-%m-%d %H:%M'), end=r.e.strftime('%Y-%m-%d %H:%M'),
                           dur=int((r.e - r.s) / pd.Timedelta('1h')) + 1, cls='old' if fr else 'new', fr=fr, cadp=cp,
                           mw=round(float(mws[r.s:r.e].mean()), 1)))
        jobs.append((i, r.s, r.e, pd.date_range(r.s - pd.Timedelta(f'{PAD}h'), r.e + pd.Timedelta(f'{PAD}h'), freq='h')))
    pd.DataFrame(events).assign(fr=lambda x: x.fr.map(lambda v: ' '.join(map(str, v))), cadp=lambda x: x.cadp.map(lambda v: ' '.join(map(str, v)))) \
        .to_csv(f'{D}/lowthr_events_p40.csv', index=False)
    N = int(sys.argv[6]) if len(sys.argv) > 6 else 50
    new = [k for k, ev in enumerate(events) if ev['cls'] == 'new']
    pick = sorted(np.random.default_rng(0).choice(new, size=min(N, len(new)), replace=False))
    events = [events[k] for k in pick]; jobs = [jobs[k] for k in pick]
    meta['events'] = events
    print('事例', len(events), '今の226事例と重なる', sum(e['cls'] == 'old' for e in events), flush=True)
    allh = sorted({t for *_, hrs in jobs for t in hrs})
    with Pool(4, initializer=MV.init, initargs=(PK, SC, THR, THR)) as pool:
        fr = dict(zip(allh, pool.map(MV.frame, allh, chunksize=16)))
    print('コマ', len(allh), flush=True)
    WP = MV.load_wp(D, allh); idx = {x['n']: i for i, x in enumerate(meta['st'])}
    for (e, s, t1, hrs), ev in zip(jobs, events):
        frames = []
        for t in hrs:
            g = dict(fr[t]); g.pop('weak', None); g.pop('fp', None); g['in'] = int(s <= t <= t1); g['v'] = None; frames.append(g)
        prof = {}
        if WP is not None:
            for code, jp in MV.WPST:
                U, V = [], []
                for t in hrs:
                    u_, v_ = [], []
                    for h in MV.WPH:
                        try: q = WP.loc[(code, h, t)]; u_.append(int(round(q.u * 10))); v_.append(int(round(q.v * 10)))
                        except KeyError: u_.append(None); v_.append(None)
                    U.append(u_); V.append(v_)
                if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
        ev['wp'] = int(bool(prof))
        json.dump(MV.clean(dict(id=e, frames=frames, prof=prof or None, ph=MV.WPH)), open(f'{O}/ev_{e}.json', 'w'), separators=(',', ':'), allow_nan=False)
    json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    print('完了', len(events))
