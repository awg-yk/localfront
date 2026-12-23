"""条件を最低条件まで緩めたときに増える事例から無作為に選んだもの(loose_sample.csv。番号1101〜)を、ビューアに cls = loose として加える(試し)。
黒い線は、その事例が増えた緩め方(グループ)の条件で引く。どのグループかはビューアに書かない(先入観なしに見るため。答えは loose_sample.csv)。
使い方: python3 make_viewer_loose.py <hourly.pkl> <stations.csv> <data> <viewer> <loose_sample.csv>   (次に make_viewer_add_slp.py)"""
import sys, json
from multiprocessing import Pool
import pandas as pd
import kanto_grid as K, make_viewer_data as MV
from kanto_profile_runs import threshold
LINE = {'風の形': (20, 50, 2.), '傾度と長さ': (30, 30, 2.), '風の差': (20, 50, 1.), '2つ以上': (30, 30, 1.), '熊谷の北': (20, 50, 2.)}   # 上位%、長さ km、風の差 m/s

if __name__ == '__main__':
    PK, SC, D, O, F = sys.argv[1:6]; one = pd.Timedelta('1h'); S = pd.read_csv(F, parse_dates=['start', 'end']); M = json.load(open(f'{O}/events.json')); M['events'] = [e for e in M['events'] if e['cls'] != 'loose']; idx = {s['n']: i for i, s in enumerate(M['st'])}
    for g, q in S.groupby('group'):
        p, MV.L_OK, K.WIND_MIN = LINE[g]; THR = threshold(D, p); H = {r.id: pd.date_range(r.start - MV.PAD * one, r.end + MV.PAD * one, freq='h') for r in q.itertuples()}; allh = sorted({t for x in H.values() for t in x})
        with Pool(4, initializer=MV.init, initargs=(PK, SC, THR, THR)) as pool: fr = dict(zip(allh, pool.map(MV.frame, allh, chunksize=4)))
        WP = MV.load_wp(D, allh); wu, wv = WP.u.to_dict(), WP.v.to_dict()
        for r in q.itertuples():
            hrs = H[r.id]; prof = {}; fs = [dict({k: v for k, v in fr[t].items() if k != 'weak'}, v=None, **{'in': int(r.start <= t <= r.end)}) for t in hrs]; print(r.id, '線のある時刻', sum(any(l['ok'] for l in f['lines']) for f in fs if f['in']), '/', sum(f['in'] for f in fs))
            for code, jp in MV.WPST:
                U, V = ([[int(round(w[(code, z, t)] * 10)) if (code, z, t) in w else None for z in MV.WPH] for t in hrs] for w in (wu, wv))
                if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
            json.dump(MV.clean(dict(id=int(r.id), frames=fs, prof=prof or None, ph=MV.WPH)), open(f'{O}/ev_{r.id}.json', 'w'), separators=(',', ':'), allow_nan=False)
            M['events'].append(dict(id=int(r.id), start=f'{r.start:%Y-%m-%d %H:%M}', end=f'{r.end:%Y-%m-%d %H:%M}', cls='loose', act=None, wp=int(bool(prof)), dur=int((r.end - r.start) / one) + 1))
    json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
