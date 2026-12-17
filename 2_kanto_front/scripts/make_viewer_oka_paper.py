"""事例ビューアの「岡(2026)の事例」に、岡の論文の3事例(2025年3月)を入れる。

  事例① 2025-03-21〜22(総観規模の前線を伴わない)   3.1節、図11〜16
  事例② 2025-03-25〜26(総観規模の前線を伴う)       3.2.1節、図17〜24
  事例③ 2025-03-27〜28(総観規模の前線を伴う)       3.2.2節、図25〜32
それぞれ2日間(1時〜翌々日0時)を1時間ごとに描く。中身は make_viewer_oka.frame と同じ(岡の方法で選んだ線、ほかの +1 m/s の等値線、
条件③④、格子法の黒線など)。ビューアのオレンジの帯(in)は、この再現(kanto_oka_method.py、16冬・11〜3月)で
①〜⑥を満たした事例の期間。岡の速さ(ov)は oka_speed.csv の値。
出力: <viewer>/oka/events.json と b_0.json
使い方: python3 make_viewer_oka_paper.py <hourly.pkl> <stations.csv> <data> <viewer>
"""
import sys, os, json, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
import make_viewer_data as MV
import make_viewer_oka as MO

CASES = [(1, '事例①', '2025-03-21', '総観規模の前線を伴わない(論文3.1節、図11〜16)'),
         (2, '事例②', '2025-03-25', '総観規模の前線を伴う(論文3.2.1節、図17〜24)'),
         (3, '事例③', '2025-03-27', '総観規模の前線を伴う(論文3.2.2節、図25〜32)')]

if __name__ == '__main__':
    PK, SC, D, VW = sys.argv[1:5]; O = f'{VW}/oka'; os.makedirs(O, exist_ok=True)
    for p in glob.glob(f'{O}/*.json'): os.remove(p)
    thr = np.load(f'{D}/nm_runs.npz')['thrs']; THR0, THRW0 = float(thr[2]), float(thr[0])
    MO.init(PK, SC, THR0, THRW0)
    meta = json.load(open(f'{VW}/events.json')); meta.pop('events')
    EV = pd.read_csv(f'{D}/oka_events.csv', parse_dates=['start', 'end'])
    SPD = pd.read_csv(f'{D}/oka_speed.csv', parse_dates=['t']); ov = {t: float(v) for t, v in zip(SPD.t, SPD.v)}
    A, S, KO = MV.A, MO.KO.S, MO.KO
    corr = lambda n, t: A[n].temp.get(t, np.nan) + KO.LAPSE * S[n][2] / 1000
    jobs = []
    for cid, name, day, note in CASES:
        hrs = pd.date_range(pd.Timestamp(day) + pd.Timedelta('1h'), pd.Timestamp(day) + pd.Timedelta('2D'), freq='h')
        det = EV[(EV.end >= hrs[0]) & (EV.start <= hrs[-1])]
        jobs.append((cid, name, note, hrs, det))
    allh = sorted({t for j in jobs for t in j[3]})
    with Pool(4, initializer=MO.init, initargs=(PK, SC, THR0, THRW0)) as pool:
        fr = dict(zip(allh, pool.map(MO.frame, allh, chunksize=4)))
    WP = MV.load_wp(D, allh); idx = {n: i for i, n in enumerate(x['n'] for x in meta['st'])}
    events, BUN = [], {}
    for cid, name, note, hrs, det in jobs:
        frames = []
        for t in hrs:
            f = dict(fr[t]); f['in'] = int(any((det.start <= t) & (det.end >= t)))
            dT = corr('館山', t) - corr('熊谷', t); tw = A['館山'].loc[t] if t in A['館山'].index else None
            f['dT'] = None if not np.isfinite(dT) else round(float(dT), 1)
            f['tw'] = None if tw is None or not np.isfinite(tw.ws) else [None if not np.isfinite(tw.wd) else int(tw.wd), round(float(tw.ws), 1)]
            f['c3'] = int(f['dT'] is not None and f['dT'] >= KO.DT_MIN)
            f['c4'] = int(tw is not None and np.isfinite(tw.ws) and tw.ws >= KO.WS_MIN and 90 <= tw.wd <= 270)
            f['ov'] = round(ov[t], 1) if t in ov else None
            f['gr'] = int(any(l['ok'] for l in f['lines']))
            frames.append(f)
        prof = None
        if WP is not None:
            prof = {}
            for code, jp in MV.WPST:
                U, V = [], []
                for t in hrs:
                    u_, v_ = [], []
                    for h in MV.WPH:
                        try: r_ = WP.loc[(code, h, t)]; u_.append(int(round(r_.u * 10))); v_.append(int(round(r_.v * 10)))
                        except KeyError: u_.append(None); v_.append(None)
                    U.append(u_); V.append(v_)
                if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
            prof = prof or None
        BUN[str(cid)] = dict(id=cid, frames=frames, prof=prof, ph=MV.WPH)
        det_s = '、'.join(f'{a:%d日%H時}〜{b:%d日%H時}' for a, b in zip(det.start, det.end)) or 'なし'
        events.append(dict(id=cid, name=name, note=note, start=hrs[0].strftime('%Y-%m-%d %H:%M'), end=hrs[-1].strftime('%Y-%m-%d %H:%M'),
                           dur=len(hrs), det=det_s, grid=round(sum(f['gr'] for f in frames) / len(frames) * 100), wp=int(prof is not None)))
        print(name, '①〜⑥を満たした期間:', det_s)
    json.dump(MO.clean(BUN), open(f'{O}/b_0.json', 'w'), separators=(',', ':'), allow_nan=False)
    meta['events'] = events
    json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
