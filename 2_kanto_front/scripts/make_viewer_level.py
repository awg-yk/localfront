"""比べる用(採用していない。2026-12-30、ユーザー「ビューアに重ねる」): 「温度傾度の平均が最大の等温線と、風の成分 1 m/s の線の中間」の線を、ビューアに黄緑で重ねる。線の決め方は kanto_wind_level_line_test.py(前線形成関数は使わない)。
2026-12-30 の調整(ユーザー「調整を入れる」): 等温線は、1地点の極大ではなく、線に沿った温度傾度の平均が一番大きいもの。風の成分は、線の向きで決めずに南風・東風の両方を試す(kanto_level_line_tune.py の「平均・自由」)
事例の期間の中は、試しと同じく、続く時刻の離れ20 km以内(1時間の途切れは可)のつながりで選ぶ。期間の前後3時間は、隣の時刻の線から20 km以内の候補のうち、温度傾度の平均が一番大きいものを1時間ずつたどる(なければそこで止める)
出力: <viewer>/level.json = {No: [[等温線の温度, 型(南・東), [[経度×1000, 緯度×1000], …]] か 0, …(frames と同じ順)]}
使い方: python3 make_viewer_level.py <hourly.pkl> <地点.csv> <data> <viewer> [風の線の値 m/s(省くと1)]"""
import sys, json, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_gradient_line_test as GL, kanto_region_line_test as RT, kanto_wind_level_line_test as WL


def one(i): return WL.cand(i, True)[1][WL.LV[0]]


def path(q): return np.c_[np.round((q[:, 0] / K.KX + 140) * 1000), np.round((q[:, 1] / K.KY + 36) * 1000)].astype(int).tolist()


if __name__ == '__main__':
    HP, SPT, D, VW = sys.argv[1:5]; WL.LV = (float(sys.argv[5]) if len(sys.argv) > 5 else 1.,); H = PR.flags(D).index; pos = {t: i for i, t in enumerate(H)}; E = json.load(open(f'{VW}/events.json'))['events']; FT = {e['id']: [pos.get(pd.Timestamp(q['t'])) for q in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']] for e in E}
    I = sorted({i for v in FT.values() for i in v if i is not None}); G = GL.setup(HP, SPT, H); RT.C = dict(xy=G['xy'], mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H = G['A'], G['B'], G['DS'], H; ok = [i for i in I if np.isfinite(RT.C['T'][i]).sum() >= 20 and np.isfinite(RT.C['V'][i]).sum() >= 20]
    with Pool(4) as pool: C = dict(zip(ok, pool.imap(one, ok, chunksize=16)))
    o = {}; w = lambda i: [(m['G'], m['xy']) for m in C.get(i, [])]
    for e in E:
        v = FT[e['id']]; s, t = pd.Timestamp(e['start']), pd.Timestamp(e['end']); k = [n for n, i in enumerate(v) if i is not None and s <= H[i] <= t]; L = [None] * len(v)
        for a, b in FL.chain([w(v[n]) for n in k]): L[k[a]] = C[v[k[a]]][b]
        for d in (1, -1):
            n = max(k) if d == 1 else min(k)
            while 0 <= n + d < len(v) and L[n]:
                q = [m for m in C.get(v[n + d], []) if FL.away(*((L[n]['xy'], m['xy']) if d == 1 else (m['xy'], L[n]['xy']))) <= FL.JUMP]; n += d
                if q: L[n] = max(q, key=lambda m: m['G'])
        o[e['id']] = [[m['c'], m['ty'], path(m['xy'])] if m else 0 for m in L]
    json.dump(o, open(f'{VW}/level.json', 'w'), ensure_ascii=False, separators=(',', ':')); a = [e for e in E if e['id'] <= 268]; print(len(I), '時刻', '事例', len(o), ' 268事例の期間中で線のある時刻', sum(bool(x) for e in a for x, i in zip(o[e['id']], FT[e['id']]) if pd.Timestamp(e['start']) <= H[i] <= pd.Timestamp(e['end'])), ' 前後も入れて', sum(bool(x) for e in a for x in o[e['id']]))
