"""11〜3月のすべての時刻に、前線ラインを引く(検出 kanto_profile_events.py が読む)。ほかに、毎時の風の指標(flags)を作る関数。
線 = 風の境目が20 km以内に並ぶ等温線(長さの条件はない。2027-01-01 から)のうち、温度傾度の合計(平均 × 長さ)が一番大きいもの(1時刻に1本。5 ℃以上の隣どうしの組と交わるものだけ)。続く時刻の離れを20 km以内とし、温度傾度の合計の和が一番大きくなるつながりを選ぶ(kanto_front_line.py の chain、choose。2026-12-30 から)。
  2026-12-24 までは、熊谷の上下の風の形を満たす時刻だけで、上位30%・40%の線も書き出していた(b96880c:archive/4_condition_tests/ の古い試しは、そのファイルを使う。作り直すには、git の履歴 8269a41 のこのスクリプトを使う)。
出力: <data>/profile_runs.csv.gz(線ごと: 時刻、しきい値、型 ty(風の境目が南風か東風か)、長さ、傾度、dv・de = 線を寒気側から暖気側へ越えるときの南風・東風成分の増え方、位置、nx・ny = 暖かい側を向く単位ベクトルの平均、c = 等温線の温度、ff = 前線形成関数の平均(参考)、c1 = はさむ組の気温差の最大(10 km より近い組は ℃/10 km)、chain = つながりの番号、core = 1 なら検出の条件(① 海からの風・② 気温差の広がり)を満たす時刻)、profile_runs_cells.npz(線が通る格子)、pair5_lines.csv.gz(core の線だけ、1時刻に1行)
使い方: python3 kanto_profile_runs.py <hourly.pkl> <stations.csv> <data> [候補.pkl(なければ作り、あれば読む)]"""
import os, sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_strong_lines as SL, kanto_pair_span as PS
from kanto_common import load_stations
PCT = (100,)   # 温度傾度のしきい値(上位何%か)。100 = しきい値なし(2026-12-28 から。それまで 20)
SEA = 5   # 海からの風の下限(m/s。藤部 1990・1992)
SEA_DIR = dict(cho=(22.5, 225), tat=(90, 270))   # 海からの風の向き: 銚子 北北東〜南西、館山 東〜西(2026-12-31 に西南西から西へ広げた)
SEA_S = 2   # 以前の条件の館山の風速(m/s)。今は使わない(archive の試し用)


def threshold(D, pct=100):
    """11〜3月の全格子・全時刻の温度傾度の上位 pct% の値(℃/100 km)。100 = しきい値なし(0。今の条件)、20 = 2026-12-28 までの条件(13.0)"""
    if pct >= 100: return 0.0
    h = np.load(f'{D}/nm_grad_hist.npz'); a, b = h['hist'], h['bins']; a = a.sum(0) if a.ndim > 1 else a; return float(b[np.searchsorted(np.cumsum(a) / a.sum(), 1 - pct / 100)])


def flags(D): return flags_of(pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True))


def cold_layer(P):
    """熊谷の寒気の層 = 下(300 m)から続く北風の層。dep = 層の上端の高さ(m、なければ0、10高度のうち観測が4未満なら欠測)、cu = 層の中の東西の風の平均(正 = 西風、つまり北西寄り。負 = 北東寄り)"""
    Z = np.arange(300, 3001, 300); U, V = (P[[f'kum_{c}{z}' for z in Z]].values for c in 'uv'); dep = np.full(len(P), np.nan); cu = dep.copy()
    for i in range(len(P)):
        ok = np.isfinite(V[i]); d = -1
        if ok.sum() < 4: continue
        for k in np.flatnonzero(ok):
            if V[i, k] >= 0: break
            d = k
        dep[i] = 0 if d < 0 else Z[d]
        if d >= 0: cu[i] = U[i, :d + 1][ok[:d + 1]].mean()
    return dep, cu


def turning(P):
    """熊谷の300〜3000 m の風向の回り(°)。風速 2 m/s 以上の高度だけで、隣り合う高度の風向の差を下から足す。正 = 時計回り(暖気移流)、負 = 反時計回り(寒気移流)。3高度未満なら欠測"""
    U, V = (P[[f'kum_{c}{z}' for z in range(300, 3001, 300)]].values for c in 'uv'); a = np.where(np.hypot(U, V) >= 2, np.degrees(np.arctan2(-U, -V)) % 360, np.nan); o = np.full(len(P), np.nan)
    for i in range(len(P)):
        q = a[i, np.isfinite(a[i])]
        if len(q) >= 3: o[i] = ((np.diff(q) + 180) % 360 - 180).sum()
    return o


def sea_wind(P, k):
    """銚子(k = cho)か館山(tat)に、海からの SEA m/s 以上の風がある時刻。向きは16方位なので、成分の丸めで境がずれないように 5° の余裕をとる"""
    a, b = SEA_DIR[k]; w = np.degrees(np.arctan2(-P[f'{k}_u'], -P[f'{k}_v'])) % 360; return (P[f'{k}_ws'] >= SEA) & (((w - a + 5) % 360) <= b - a + 10)


def flags_of(P):
    """sea_cho・sea_tat = 銚子・館山の海からの風(検出に使う)、dep・turn = 熊谷の寒気の層の厚さと上空への風向の回り(総観規模の前線の形を外すのに使う)。
    ほか(kat, kum, sfc, sea_s, sea_e など)は、以前の条件や比べる試しに使う値"""
    dep, cu = cold_layer(P)
    mx = lambda s, a, b: P[[f'{s}_v{z}' for z in range(a, b + 1, 300)]].max(axis=1)
    return pd.DataFrame(dict(kat=mx('kat', 600, 1500), katm=P[[f'kat_v{z}' for z in range(600, 1501, 300)]].mean(axis=1), kat_low=P[['kat_v600', 'kat_v900']].mean(axis=1), kum=mx('kum', 900, 2700), kum_low=P[['kum_v300', 'kum_v600']].mean(axis=1), sfc=P.sfc_v, sfcu=P.sfc_u, dep=dep, cu=cu, turn=turning(P), sea_cho=sea_wind(P, 'cho'), sea_tat=sea_wind(P, 'tat'), sea_e=-P.cho_u, sea_s=(P.tat_ws >= SEA_S) & (P.tat_v >= 0)))


def one(i):
    """1時刻の候補のうち、5 ℃以上の組と交わる線"""
    d0 = abs(T[i][A] - T[i][B]) / np.minimum(DS, 10) * 10; o = []
    if not np.isfinite(d0).any() or np.nanmax(d0).round(3) < SL.T_MIN: return o     # 5 ℃以上の組が1つもない
    F, V, U = (K.interp(xy, z[i], mask) for z in (T, Vs, Us))
    if np.isnan(F).all() or np.isnan(V).all(): return o
    for m in FL.candidates(FL.prepare(F, V, U)):
        s = SL.sides(xy, A, B, m); d = (T[i][A] - T[i][B]) * s; k = (s != 0) & np.isfinite(d)
        if not k.any(): continue
        c1 = (d / np.minimum(DS, 10) * 10)[k].max().round(3)
        if c1 >= SL.T_MIN: o.append(dict(w=FL.total(m), q=m['xy'][::2].astype(np.float32), c=m['c'], ty=m['ty'], len=m['len'], G=m['G'], ff=m['ff'], dv=m['dv'], de=m['de'], lat=m['lat'], lon=m['lon'], nx=m['nx'], ny=m['ny'], pairs=int(k.sum()), d1=d[k].max().round(3), c1=c1))
    return o



def moved(a):
    """選んだ線 a = (時刻の番号, 候補)の線が通る格子"""
    i, m = a; L = FL.lines(*(K.interp(xy, z[i], mask) for z in (T, Vs, Us)), 0, pick=(m['c'], m['lat'], m['lon'])); return FL.cells(L[0]['xy'])


PAD = 3     # 時間(ビューアが事例の前後に表示する長さ)


def runs_of(on):
    """on の時刻の、1時間の途切れまでを許した続き [(初め, 終わり + 1), …]"""
    k = np.flatnonzero(on); e = np.flatnonzero(np.diff(k) > 2); return [] if not len(k) else [(int(k[a]), int(k[b]) + 1) for a, b in zip(np.r_[0, e + 1], np.r_[e, len(k) - 1])]


def pick_run(a):
    """続き a = (初め, 候補) を、つながりに分ける。一番合計の大きいつながりを選び、その前と後ろで繰り返す"""
    s, Q = a; o, todo = [], [(0, len(Q))]
    while todo:
        i, j = todo.pop(); p = FL.chain(Q[i:j])
        if p: p = [(k + i, m) for k, m in p]; o.append([(k + s, m) for k, m in p]); todo += [(i, p[0][0]), (p[-1][0] + 1, j)]
    return o


def choose(C, on, pool):
    """C = 毎時の候補、on = 検出の条件 ①② を満たす時刻。戻り値 {時刻の番号: (候補の番号, つながりの番号, core)}。core 1 = ①② を満たす時刻だけでつないだ線、0 = そのほかの時刻(ビューアに描くだけ。まず core の線から前後へ JUMP km 以内でたどり、core の線とその続きから PAD 時間より離れた残りは、風の条件なしで同じようにつなぐ)"""
    S = {}; has = np.array([len(q) > 0 for q in C]); n = 0; w = lambda q: [(z['w'], z['q']) for z in q]
    def run(ok, core):
        nonlocal n
        L = [(a, [w(C[i]) if ok[i] else [] for i in range(a, b)]) for a, b in runs_of(ok)]
        for ch in (c for r in pool.imap(pick_run, L, chunksize=8) for c in r):
            n += 1
            for k, m in ch: S[k] = (m, n, core)
    run(has & on, 1); g = lambda k: C[k][S[k][0]]['q']; core = sorted(S); near = lambda i, k: FL.away(g(i), k) <= FL.JUMP if i in S else True; back = lambda k, i: FL.away(k, g(i)) <= FL.JUMP if i in S else True
    for st in (1, -1):
        for k0 in (core if st == 1 else core[::-1]):
            k = k0 + st
            while 0 <= k < len(C) and k not in S and has[k]:
                q = [(z['w'], m) for m, z in enumerate(C[k]) if near(k - 1, z['q']) and back(z['q'], k + 1)]
                if not q: break
                S[k] = (max(q)[1], S[k0][1], 0); k += st
    used = np.zeros(len(C), bool); used[list(S)] = True; used = np.convolve(used, np.ones(2 * PAD + 1), 'same') > .5     # 選んだ線の前後 PAD 時間(途切れの時刻も)には、20 kmを超えて離れた別の線を入れない
    run(has & ~used, 0); return S


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; CP = sys.argv[4] if len(sys.argv) > 4 else None; f = flags(D); H = f.index; print('時刻', len(H), flush=True)
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(H).values for n in N], float).T; T, ws, wd = g('temp'), g('ws'), np.radians(g('wd'))
    Vs, Us = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); del P; A, B = np.triu_indices(len(N), 1); k = SL.neighbours(xy); A, B = A[k], B[k]; DS = np.hypot(*(xy[A] - xy[B]).T)
    if CP and os.path.exists(CP): C = pickle.load(open(CP, 'rb'))
    else:
        with Pool(4) as p: C = list(p.imap(one, range(len(H)), chunksize=32))
        if CP: pickle.dump(C, open(CP, 'wb'))
    with Pool(4) as p: S = choose(C, ((f.sea_cho | f.sea_tat) & (PS.read(D).span.reindex(H) >= PS.SPAN)).values, p)
    ks = sorted(S)
    with Pool(4) as p: Z = dict(zip(ks, p.imap(moved, [(k, C[k][S[k][0]]) for k in ks], chunksize=32)))
    X = [(H[k], PCT[0], ty, m, S[k][1], S[k][2]) for k in ks for m in [C[k][S[k][0]]] for ty in m['ty']]; COL = 'len G dv de lat lon nx ny c ff c1 pairs d1'.split()
    d = pd.DataFrame([(t, p, ty, *[m[c] for c in COL], ch, core) for t, p, ty, m, ch, core in X], columns=['t', 'pct', 'ty', *COL, 'chain', 'core']); d.round(3).to_csv(f'{D}/profile_runs.csv.gz', index=False); np.savez_compressed(f'{D}/profile_runs_cells.npz', n=[len(Z[k]) for k in ks for _ in C[k][S[k][0]]['ty']], cells=np.concatenate([Z[k] for k in ks for _ in C[k][S[k][0]]['ty']]).astype(np.int32))
    q = d[d.core == 1].drop_duplicates('t'); q.assign(k=1)['t k len G dv de lat lon pairs d1 c1'.split()].round(3).to_csv(f'{D}/pair5_lines.csv.gz', index=False); print('線のある時刻', d.t.nunique(), ' ①②を満たし線のある時刻', len(q), ' つながり', q.chain.nunique())
