"""検出の条件② 気温と風がどちらも不連続な組の数(2027-01-01 ユーザーが採用。同じ日の前の版は kanto_pair_span.py = つながった組で50 km 以上。つながりが1地点で切れて事例を落とすのと、決まりが複雑なのでやめた)。地点の観測だけで、毎時に計算する(格子の補間や線は使わない)。
  使う地点 = 北緯 LAT_MAX = 36.5 度より南の52地点(2027-01-01、ユーザーが採用)。北の奥の8地点(大田原・北茨城・大子・那須烏山・常陸大宮・鹿沼・日立・宇都宮)は、冬型の風のときに冷気がたまった谷とまわりの気温差を数えてしまうので使わない(比較は kanto_region_station_test.py)。不連続線の計算には今までどおり60地点を使う
  組 = 使う地点の中で隣どうしの2地点(使う地点だけで作ったドロネーの網、DMAX = 40 km 以内)で、次をすべて満たすもの
    気温: T_MIN = 5 ℃ 以上の差(10 km より近い組だけ ℃/10 km)
    風1: 暖かい側の地点に海からの風がある(南風か東風の成分が 0 より大きい)。2027-01-02 までは、冷たい側に同じ成分がないこと(0 以下)も求めていた。南南西の強い風と西南西の弱い風のように、風がぶつかっていても落ちるのでやめた(ユーザーが採用。比較は kanto_same_component_test.py)
    風2: 次のどちらか(2027-01-01 に直した。それまでは、同じ向きの風の速さの差だけでもすれ違いとして数えていた)
      ぶつかる = 2地点の風の差(暖かい側 - 冷たい側)の、暖かい側 → 冷たい側の向きの成分が 0 より大きい
      反対向きにすれ違う = 2地点を結ぶ線に直角な成分(暖かい側から冷たい側を見て右が正)が、暖かい側で正、冷たい側で 0 以下(低気圧性)。冷たい側が静穏の組は、向きがないのですれ違いには数えない(2027-01-02、ユーザーが採用。それまでは 0 以下として数えていて、暖かい側だけ風が強い組が入っていた。比較は kanto_calm_passing_test.py)
      風1・風2 とも、2027-01-02 までは 0 ではなく 1 m/s を境にしていた(ユーザーが採用。根拠のあいまいな数字をなくし、風の向きだけで決める。比較は kanto_zero_wind_test.py)。静穏は風0とし、ぶつかるかどうかはそのまま見る
  条件② = 組が N_MIN = 2 組以上(線が三角形を1つ通り抜けると、辺を2本横切る。組が隣り合うことは求めない。3組だと、前線が東岸に沿う CAD 型の事例を落とすので、2027-01-01 に 3 → 2 に変えた)
条件を満たす時刻 met = ① 海からの風 と ② が同時に満たされ、それが DUR = 6 時間以上続く(1時間の途切れは可)期間の中の、①② を満たす時刻。事例 = その期間
出力: <data>/pair_count.csv.gz(t, n5 = 5 ℃以上の組の数(風は問わない), n1 = 風1 も満たす組の数, n = 条件②の組の数)
使い方: python3 kanto_pair_count.py <hourly.pkl> <地点.csv> <data>"""
import sys, pickle
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
from kanto_grid_cells import event_spans
from kanto_pair_span import pairs, warm_sea as five
N_MIN, DUR, LAT_MAX, W_MIN = 2, 6, 36.5, 1e-9   # W_MIN = 0 より大きいとみなす風の成分(m/s。計算の丸めで 0 がわずかに正になるのを除くための値)


def read(D): return pd.read_csv(f'{D}/pair_count.csv.gz', index_col='t', parse_dates=True)


def net(S, N, xy):
    """条件②に使う隣どうしの組。S = 地点の緯度・経度、N = 地点名、xy = 位置(km)。北緯 LAT_MAX 度より南の地点だけで網を作り、地点の番号は N の番号で返す"""
    k = np.flatnonzero([float(S[n][0]) < LAT_MAX for n in N]); A, B = pairs(np.asarray(xy, float)[k]); return k[A], k[B]


def counted(T, V, U, xy, A, B):
    """T・V(南風成分)・U(西風成分) = (時刻, 地点)。戻り値 = 5 ℃以上か(時刻, 組)、風1 も満たすか、条件②に数えるか、暖かい側・冷たい側の地点の番号"""
    DS = np.hypot(*(xy[A] - xy[B]).T); v, _, h, c = five(T, V, U, A, B, DS); r = np.arange(len(T))[:, None]; nx, ny = (xy[c] - xy[h]).transpose(2, 0, 1) / DS; hn, cn, hp, cp = (U[r, k] * p + V[r, k] * q for p, q in ((nx, ny), (ny, -nx)) for k in (h, c))
    with np.errstate(invalid='ignore'): one = v & ((V[r, h] >= W_MIN) | (-U[r, h] >= W_MIN)); return v, one, one & ((hn - cn >= W_MIN) | (hp >= W_MIN) & (cp < W_MIN) & ((U[r, c] != 0) | (V[r, c] != 0))), h, c


def runs(on):
    """on(毎時)が DUR 時間以上続く期間(1時間の途切れは可)。冬ごとに分けて調べる"""
    blk = (on.index.to_series().diff() != pd.Timedelta('1h')).cumsum().values; return [s for _, q in on.groupby(blk) for s in event_spans(q, min_h=DUR)]


def met(sea, n):
    """sea = 海からの風があるか(毎時)、n = 組の数。戻り値 = 条件を満たす時刻か(毎時)"""
    c = sea.astype(bool) & (n.reindex(sea.index) >= N_MIN); on = pd.Series(False, c.index)
    for a, b in runs(c): on[a:b] = True
    return on & c


def clusters(on):
    """met の時刻から事例を作る。戻り値 = 開始・終了・条件を満たす時刻の数 n"""
    return pd.DataFrame([(a, b, int(on[a:b].sum())) for a, b in runs(on)], columns=['start', 'end', 'n'])


if __name__ == '__main__':
    HP, SPT, D = sys.argv[1:4]; I = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True).index; P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = np.asarray(K.station_xy(S, N), float); g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T
    T, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); V, U = np.where(ws == 0, 0, -ws * np.cos(wd)), np.where(ws == 0, 0, -ws * np.sin(wd)); v, one, ok, _, _ = counted(T, V, U, xy, *net(S, N, xy))
    O = pd.DataFrame(dict(n5=v.sum(1), n1=one.sum(1), n=ok.sum(1)), index=pd.Index(I, name='t')); O.to_csv(f'{D}/pair_count.csv.gz'); print(len(O), '組のある時刻', int((O.n > 0).sum()), f' {N_MIN}組以上', int((O.n >= N_MIN).sum()))
