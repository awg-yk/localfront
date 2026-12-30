"""ビューアの前線ライン(黒い線)を、「風の境目(風の成分 1 m/s の線)が±20 kmに50 km以上並ぶ等温線のうち、線に沿った温度傾度の平均が一番大きいもの」にする(2026-12-30、ユーザー「ビューアに入れる」。等温線そのもので、動かさない。kanto_simple_rule_test.py の「並ぶ20km」と同じ)。前の黒い線(前線形成関数の線。make_viewer_data.py・make_viewer_pair.py)を置きかえるので、make_viewer_pair.py・sync_viewer_list.py のあと、pack_viewer.py の前に、最後に動かす。
線の決め方は kanto_wind_level_line_test.py(前線形成関数は使わない)。ただし風の線との中間へは動かさない(MOVE)。風の成分は、線の向きで決めずに南風・東風の両方を試す(kanto_level_line_tune.py の「平均・自由」)
事例の期間の中は、続く時刻の離れ20 km以内(1時間の途切れは可)のつながりで選ぶ。期間の前後3時間は、隣の時刻の線から20 km以内の候補のうち、温度傾度の平均が一番大きいものを1時間ずつたどる(なければそこで止める)
書きかえるもの: ev_<No>.json の lines(c = 等温線の温度、w = 南風か東風)と v(前線の速度。kanto_speed.py の step_speed と同じ測り方で、期間の中の3時間の移動平均)、pair.json の e(線そのものと交わる隣どうしの組。10 km より近い組だけ ℃/10 km)。事例の一覧(events.json)と、停滞・中間・移動の分け方は変えない
使い方: python3 make_viewer_level.py <hourly.pkl> <地点.csv> <data> <viewer> [風の線の値 m/s(省くと1)]"""
import sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_gradient_line_test as GL, kanto_region_line_test as RT, kanto_edge_cut_line_test as EC, kanto_speed as KS, kanto_wind_level_line_test as WL, kanto_zero_wind_mean_line_test as ZW
ZW.move = lambda u, m, d: u     # MOVE: 等温線を動かさない(5 ℃以上の組との交わりも、等温線そのもので見る)


def one(i): return WL.cand(i, True)[1][WL.LV[0]]


def path(q): return np.round(np.c_[q[:, 0] / K.KX + 140, q[:, 1] / K.KY + 36], 3).tolist()


def pairs(i, m):
    """線と交わる隣どうしの組 [[地点, 地点, (暖気側 − 寒気側)×10(切り捨て)], …] と、最大の差"""
    v, d, k = EC.crossed(i, m['xy'], m); v = np.round(v / np.minimum(d, 10) * 10, 3); return [[int(a), int(b), int(np.floor(x * 10 + 1e-6))] for a, b, x in zip(RT.A[k], RT.B[k], v)], float(v.max())


def speeds(L, k):
    """期間の中(コマの番号 k)の、毎時の速度の3時間の移動平均 {コマの番号: km/h}"""
    st = {n: dict(P=(q := KS.resample(L[n]['xy'])), n=FL.normal(q, L[n]['base']['xy'], L[n]['base']['wn'])) for n in k if L[n]}; v = pd.Series({n: KS.step_speed(st[n - 1], st[n])[0] for n in k if n in st and n - 1 in st}, dtype=float).dropna(); return v.rolling(3, center=True, min_periods=2).mean().dropna().round(1).to_dict()


if __name__ == '__main__':
    HP, SPT, D, VW = sys.argv[1:5]; WL.LV = (float(sys.argv[5]) if len(sys.argv) > 5 else 1.,); W = PR.flags(D); H = W.index; sea = (W.sea_cho | W.sea_tat).values; pos = {t: i for i, t in enumerate(H)}; MM = json.load(open(f'{VW}/events.json')); E = MM['events']; FT = {e['id']: [pos.get(pd.Timestamp(q['t'])) for q in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']] for e in E}
    I = sorted({i for v in FT.values() for i in v if i is not None}); G = GL.setup(HP, SPT, H); RT.C = dict(xy=G['xy'], mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H = G['A'], G['B'], G['DS'], H; ok = [i for i in I if np.isfinite(RT.C['T'][i]).sum() >= 20 and np.isfinite(RT.C['V'][i]).sum() >= 20]
    with Pool(4) as pool: C = dict(zip(ok, pool.imap(one, ok, chunksize=16)))
    assert [n.split('（')[0] for n in G['N']] == [q['n'].split('（')[0] for q in MM['st']]; PJ = json.load(open(f'{VW}/pair.json')); cnt = dict(線=0, 期間中=0, 六=0); w = lambda i: [(m['G'], m['xy']) for m in C.get(i, [])]
    for e in E:
        v = FT[e['id']]; s, t = pd.Timestamp(e['start']), pd.Timestamp(e['end']); k = [n for n, i in enumerate(v) if i is not None and s <= H[i] <= t]; L = [None] * len(v)
        for a, b in FL.chain([w(v[n]) for n in k]): L[k[a]] = C[v[k[a]]][b]
        for d in (1, -1):
            n = max(k) if d == 1 else min(k)
            while 0 <= n + d < len(v) and L[n]:
                q = [m for m in C.get(v[n + d], []) if FL.away(*((L[n]['xy'], m['xy']) if d == 1 else (m['xy'], L[n]['xy']))) <= FL.JUMP]; n += d
                if q: L[n] = max(q, key=lambda m: m['G'])
        p = f"{VW}/ev_{e['id']}.json"; d = json.load(open(p)); sp = speeds(L, k); R = [pairs(v[n], m) if m else ([], None) for n, m in enumerate(L)]
        for n, (f, m) in enumerate(zip(d['frames'], L)):
            f['lines'] = [dict(ok=1, ty=m['ty'], w=m['ty'], len=round(FL.length(m['xy'])), G=round(m['G']), c=m['c'], p=path(m['xy']))] if m else []; f['v'] = sp.get(n); f.pop('iso', None)
        json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':')); z = [R[n][1] for n in k if R[n][1] is not None]
        if str(e['id']) in PJ['e']: PJ['e'][str(e['id'])] = dict(h5=len(z), h=int((t - s) / pd.Timedelta('1h')) + 1, m=int(np.floor(max(z) * 10 + 1e-6)) if z else None, f=[[None if x is None else int(np.floor(x * 10 + 1e-6)), int(bool(i is not None and sea[i])), q] for (q, x), i in zip(R, v)])
        if e['id'] <= 268: cnt['線'] += sum(bool(m) for m in L); cnt['期間中'] += len(z); cnt['六'] += len(z) >= 6; assert not z or min(z) >= 5
    json.dump(PJ, open(f'{VW}/pair.json', 'w'), separators=(',', ':')); print(len(I), '時刻', len(E), '事例 268事例:', cnt)
