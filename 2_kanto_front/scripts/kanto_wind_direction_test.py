"""風の不連続の決め方の比較(2027-01-01、ユーザー「No.56 の銚子–鹿嶋・銚子–香取は、どちらも南西風で銚子のほうが速いだけ。ぶつかっても、すれ違ってもいない」)。
数える組 = 隣どうしで 5 ℃以上、暖かい側だけに海からの風(片側)、さらに次のどれか。① 海からの風と同時に n 組以上が6時間以上続く事例を数える
  今   = 風の差(暖かい側 - 冷たい側)の、ぶつかる向きか低気圧性にすれ違う向きの成分が 1 m/s 以上(速さの差だけでも通る)
  寄   = ぶつかる向きの成分だけで 1 m/s 以上
  離無 = 今 かつ ぶつかる向きの成分が 0 以上(2地点の風が離れていかない)
  逆   = 今 かつ その向きの成分が、暖かい側と冷たい側で反対向き(冷たい側は 0 以下)
  寄逆 = 寄 または すれ違いの成分が反対向きで差 1 m/s 以上
  角x  = 今 かつ (冷たい側が 1 m/s 未満 または 風向の差が x° 以上)
使い方: python3 kanto_wind_direction_test.py <hourly.pkl> <地点.csv> <data> <前の一覧(目で確認した57事例)のフォルダ> <候補の線 C.pkl>"""
import sys, pickle
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_pair_count as PC
from kanto_common import load_stations
from kanto_profile_eval import hit, events
HP, SPT, D, D0, CP = sys.argv[1:6]; M = ['今', '寄', '離無', '逆', '寄逆', '角45', '角60', '角90']
P = pickle.load(open(HP, 'rb')); St = load_stations(SPT); ALL = [n for n in St if n in P]; P = {n: P[n][~P[n].index.duplicated()] for n in ALL}; f = PR.flags(D); w = (f.sea_cho | f.sea_tat).astype(bool); I = f.index


def masks(N, h):
    """戻り値 = {決め方: 数える組か(時刻, 組)}, 組の地点, 位置"""
    xy = np.asarray(K.station_xy(St, N), float); A, B = PC.pairs(xy); T, ws, wd = (np.array([P[n][k].reindex(h).values for n in N], float).T for k in ('temp', 'ws', 'wd')); wd = np.radians(wd); V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); _, one, _, a, b = PC.counted(T, V, U, xy, A, B)
    r = np.arange(len(h))[:, None]; nx, ny = (xy[b] - xy[a]).transpose(2, 0, 1) / np.hypot(*(xy[A] - xy[B]).T); hn, cn, hp, cp = (U[r, k] * p + V[r, k] * q for p, q in ((nx, ny), (ny, -nx)) for k in (a, b)); an = np.abs((np.degrees(wd[r, a] - wd[r, b]) + 180) % 360 - 180)
    with np.errstate(invalid='ignore'):
        cv, cy = hn - cn, hp - cp; now = one & (np.maximum(cv, cy) >= 1); o = {'今': now, '寄': one & (cv >= 1), '離無': now & (cv >= 0), '逆': one & ((cv >= 1) & (cn <= 0) | (cy >= 1) & (cp <= 0)), '寄逆': one & ((cv >= 1) | (cy >= 1) & (cp <= 0) & (hp > 0))}
        for x in (45, 60, 90): o[f'角{x}'] = now & ((ws[r, b] < 1) | (an >= x))
    return o, A, B, xy


if __name__ == '__main__':
    ts = lambda s: pd.Timestamp(s.replace('時', ':00')); Q = pd.read_csv(f'{D}/paper_cases.csv'); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0)); PP = []
    for r in Q.itertuples():
        a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); h = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); N = [n for n in ALL if P[n][['temp', 'ws']].reindex(h).notna().all(axis=1).mean() > .5]
        Y = pd.DataFrame({f'{k}_{q}': v for k, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(h)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); PP.append((r, a, b, h, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).values.astype(bool), {m: q.sum(1) for m, q in masks(N, h)[0].items()}))
    G, A, B, xy = masks(ALL, I); mid = (xy[A] + xy[B]) / 2; syn = lambda a, b: (f.dep[a:b].dropna() >= PE.COLD_H).mean() >= PE.COLD_SHARE and f.turn[a:b].mean() <= -PE.TURN
    R = lambda p: (lambda x: x[x.excluded.isna()])(pd.read_csv(f'{p}/event_exclusions.csv', parse_dates=['start', 'end'])); J, J1 = R(D0), R(D); C = J[J.label.notna()]; C1 = J1[J1.label.notna()]; L = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); BAD = L[L.excluded.isin(['総観規模の前線', '局地前線ではない'])]; ov = lambda E, a, b: bool(((E.start <= b) & (E.end >= a)).any())
    LN = pickle.load(open(CP, 'rb')); t0 = pd.Series(np.arange(len(I)), I); O = []
    for m in M:
        c = G[m].sum(1)
        for n in (2, 3, 4):
            on = w.values & (c >= n); E = events(on, I, 6); E = E[[not syn(a, b) for a, b in zip(E.start, E.end)]]; pa = [(r.種類 != '局地前線なし', ov(events(s & (q[m] >= n), h, 6), a, b), str(a.date())) for r, a, b, h, s, q in PP]; far = []; cl = []
            for a, b in zip(E.start, E.end):
                x = y = 0
                for i in range(t0[a], t0[b] + 1):
                    if not on[i] or not LN[i]: continue
                    l = max(LN[i], key=lambda z: z['w']); k = cKDTree(l['q']).query(mid[G[m][i]])[0] > 20; x += k.sum(); y += len(k); cl.append(not k.any())
                far.append(x / y if y else 1)
            O.append(dict(決め方=m, 組=n, 事例=len(E), 論文15=sum(y for x, y, _ in pa if x), 前線なし=sum(y for x, y, _ in pa if not x), 確認57=hit(E, C), 今の確認44=hit(E, C1), 今の203=hit(E, J1), 総観など15=hit(E, BAD), 離れた事例=int((np.array(far) >= .5).sum()), 線のそば=round(np.mean(cl), 2), No56=ov(E, *J1[J1.event == 56][['start', 'end']].values[0]), 論文で外れる=' '.join(d for x, y, d in pa if x and not y)))
    pd.options.display.width = 250; pd.options.display.max_columns = 30; print(pd.DataFrame(O).to_string())
