"""【前の版】検出の条件② つながった気温差の長さ(今の条件は kanto_pair_count.py。このファイルは、隣どうしの組 pairs と、warm_sea の中の 5 ℃以上・暖かい側の判定を今も使い、ほかは試しのスクリプトのために残す)。(2027-01-01 に採用し、同じ日にやめた。同じ日の前の版は、つながりを問わず一番遠い2組で測っていた(ce0fcca)。離れた所の関係ない気温差まで結んでしまうのでやめた)。地点の観測だけで、毎時に計算する(格子の補間や線は使わない)。
  組 = 隣どうしの2地点(ドロネーの網、DMAX = 40 km 以内)で、気温差が T_MIN = 5 ℃ 以上(10 km より近い組だけ ℃/10 km)、かつ、暖かい側の地点だけに海からの風がある(南風か東風の成分が、暖かい側で W_LV = 1 m/s 以上、冷たい側で 1 m/s 未満。南風と東風は別々に調べ、どちらかが当てはまればよい)
  つながり = 同じ地点を使う組どうしをつないだもの
  長さ span = 1つのつながりの中で、一番遠い2組の中点の距離(km)。つながりが2つ以上あれば、一番長いもの。組が1つだけなら 0、なければ欠測。
    端の地点どうしで測らないのは、房総の内陸など、1〜2地点だけの冷えのまわりでも50 km を超えるため(図 explain_chain_ends.py)。組は40 km 以内なので、同じ地点に集まる組だけなら中点は40 km 以内に収まる
  条件② = span が SPAN = 50 km 以上(アメダスの間隔の約2倍)
条件を満たす時刻 met = ① 海からの風が SEA_H = 6 時間以上続く期間(1時間の途切れは可)の中で、海からの風があり、② を満たす時刻。② には続く時間の条件はない
事例 clusters = met の時刻の集まり。GAP = 6 時間を超えてあいたら(次の時刻が7時間以上あと)別の事例にする。期間は最初の met の時刻から最後の met の時刻まで
出力: <data>/pair_span.csv.gz(t, n5 = 5 ℃以上の組の数(風は問わない), n = 組の数, m = 一番長いつながりの組の数, span, a・b = 一番遠い2組の地点名(暖かい側-冷たい側))
使い方: python3 kanto_pair_span.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_strong_lines as SL, kanto_front_line as FL
from kanto_common import load_stations
from kanto_grid_cells import event_spans
SPAN, SEA_H, GAP = 50.0, 6, 6


def read(D): return pd.read_csv(f'{D}/pair_span.csv.gz', index_col='t', parse_dates=True)


def pairs(xy):
    """隣どうしの組(地点の番号 A, B)"""
    A, B = np.triu_indices(len(xy), 1); k = SL.neighbours(xy); return A[k], B[k]


def warm_sea(T, V, U, A, B, DS, w=FL.W_LV):
    """T・V(南風成分)・U(西風成分) = (時刻, 地点)。戻り値 = 5 ℃以上か(時刻, 組)、条件②に数える組か、暖かい側・冷たい側の地点の番号。w = 風の成分の境(m/s)。今の条件の風は kanto_pair_count.counted で判定する"""
    d = T[:, A] - T[:, B]; v = np.nan_to_num((np.abs(d) / np.minimum(DS, 10) * 10).round(3)) >= SL.T_MIN; h, c, r = np.where(d > 0, A, B), np.where(d > 0, B, A), np.arange(len(T))[:, None]
    with np.errstate(invalid='ignore'): return v, v & (((V[r, h] >= w) & (V[r, c] < w)) | ((-U[r, h] >= w) & (-U[r, c] < w))), h, c


def groups(a, b):
    """同じ地点を使う組どうしをつなぐ。戻り値 = 組ごとの、つながりの番号"""
    g = np.arange(len(a)); J = (a[:, None] == a) | (a[:, None] == b) | (b[:, None] == a) | (b[:, None] == b)
    while True:
        n = np.where(J, g, len(a)).min(1)
        if (n == g).all(): return g
        g = n


def span(ok, xy, A, B):
    """1時刻の、数える組 ok から (組の番号 k, 長さ km, 一番遠い2組の k の中の位置, 一番長いつながりの k の中の位置)。組がなければ ([], nan, None, [])"""
    k = np.flatnonzero(ok)
    if not len(k): return k, np.nan, None, k
    M = (xy[A[k]] + xy[B[k]]) / 2; g = groups(A[k], B[k]); d = np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1)); d = np.where(g[:, None] == g, d, -1); z = np.unravel_index(d.argmax(), d.shape); return k, float(d.max()), z, np.flatnonzero(g == g[z[0]])


def met(sea, sp):
    """sea = 海からの風があるか(毎時)、sp = 長さ。戻り値 = 条件を満たす時刻か(毎時)"""
    on = pd.Series(False, sea.index); blk = (sea.index.to_series().diff() != pd.Timedelta('1h')).cumsum().values     # 冬ごとに分ける
    for _, s in sea.groupby(blk):
        for a, b in event_spans(s, min_h=SEA_H): on[a:b] = True
    return on & sea & (sp.reindex(sea.index) >= SPAN)


def clusters(on):
    """条件を満たす時刻の集まり(GAP 時間までの途切れは可)。戻り値 = 開始・終了・条件を満たす時刻の数 n"""
    t = on.index[on.values]; g = np.r_[True, np.diff(t) > pd.Timedelta(hours=GAP)].cumsum() if len(t) else []; return pd.DataFrame([(q.iloc[0], q.iloc[-1], len(q)) for _, q in t.to_series().groupby(g)], columns=['start', 'end', 'n'])


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; I = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T
    T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); A, B = pairs(xy); v, ok, h, c = warm_sea(T, V, U, A, B, np.hypot(*(xy[A] - xy[B]).T)); o = []
    for i in range(len(I)): k, d, z, m = span(ok[i], xy, A, B); nm = lambda q: f'{N[h[i, k[q]]]}-{N[c[i, k[q]]]}'; o.append((int(v[i].sum()), len(k), len(m), round(d, 2), *([nm(z[0]), nm(z[1])] if z else ['', ''])))
    O = pd.DataFrame(o, columns=['n5', 'n', 'm', 'span', 'a', 'b'], index=pd.Index(I, name='t')); O.to_csv(f'{D}/pair_span.csv.gz'); print(len(O), '組のある時刻', int((O.n > 0).sum()), f' {SPAN:.0f} km 以上', int((O.span >= SPAN).sum()))
