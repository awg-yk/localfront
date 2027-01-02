"""比べる用(採用していない。2027-01-02、ユーザー「いったんそれで見たいです」): 風の見方を②とそろえた線を、ビューアに紫で重ねる。
線の引き方は kanto_same_wind_line_test.py の「途切れ40 km、海の側あり、必ず横切る = ②の組、選び方 傾度」。時刻のつなぎ方は今の線と同じ(kanto_profile_runs.choose。①② を満たす時刻を先につなぎ、ほかの時刻はその続き)
出力: <viewer>/samewind.json = {No: [[印, [[経度×1000, 緯度×1000], …]] か 0, …(frames と同じ順)]}。局地前線の事例だけ。印 0 = ①② を満たし6時間以上続く時刻、1 = そのほか
使い方: python3 make_viewer_samewind.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_pair_count as PC, kanto_profile_runs as PR, kanto_strong_lines as SL, kanto_same_wind_line_test as M
from kanto_common import load_stations
CLS = {'stationary', 'middle', 'moving', 'none'}; KEY = (40, 1, 1)


def path(q): return np.c_[np.round((q[:, 0] / K.KX + 140) * 1000), np.round((q[:, 1] / K.KY + 36) * 1000)].astype(int).tolist()


if __name__ == '__main__':
    HP, SPT, D, VW = sys.argv[1:5]; f = PR.flags(D); H = f.index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P
    V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); net = PC.net(S, N, xy); _, _, ok, h, c = PC.counted(T, V, U, xy, *net); t5 = SL.T_MIN; SL.T_MIN = .05; wi = PC.counted(T, V, U, xy, *net)[2]; SL.T_MIN = t5
    on = PC.met(f.sea_cho | f.sea_tat, pd.Series(ok.sum(1), H)).values; pos = {t: i for i, t in enumerate(H)}; E = json.load(open(f'{VW}/events.json'))['events']; FT = {e['id']: [pd.Timestamp(q['t']) for q in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']] for e in E if e['cls'] in CLS}
    I = sorted({pos[t] for v in FT.values() for t in v if t in pos}); M.__dict__.update(T=T, xy=xy, mask=K.make_mask(xy), wi=wi, ok=ok, h=h, c=c, JOINS=(KEY,)); C = [[] for _ in H]
    with Pool(4) as p:
        for i, r in zip(I, p.imap(M.one, I, chunksize=16)): C[i] = [dict(w=m['傾度'], q=m['q'][::2]) for m in r[KEY]]
        R = PR.choose(C, on, p)
    at = lambda t: [int(not on[pos[t]]), path(C[pos[t]][R[pos[t]][0]]['q'])] if pos.get(t) in R else 0
    O = {k: [at(t) for t in v] for k, v in FT.items()}; json.dump(O, open(f'{VW}/samewind.json', 'w'), separators=(',', ':')); z = [x for v in O.values() for x in v]; print('事例', len(O), '時刻', len(z), '線あり', sum(x != 0 for x in z), '条件を満たす', sum(x != 0 and not x[0] for x in z), '満たすのに線なし', sum(on[pos[t]] and x == 0 for k, v in FT.items() for t, x in zip(v, O[k]) if t in pos), '線のない事例', [k for k, v in O.items() if not any(x and not x[0] for x in v)])
