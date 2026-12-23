"""試し(2026-12-23 ユーザー「弱風時の風向のばらつきで、南風成分の等値線の位置が大幅にずれる気がする」)。
風速2 m/s 未満の地点の風向だけをでたらめに変えて(風速はそのまま、4回)、風の等値線と前線ラインが何 km 動くかを測る。等値線の値と風のならし方を変えて比べる。
  動き = もとの等値線(今の前線ラインから30 km 以内の部分)の各点から、変えたあとの等値線までの距離。線がなくなったときは「消える」に数える
  等温線との差 = 真ん中の気温(両側20 km の平均)の等温線の各点から、風の等値線までの距離。余計な線 = 前線ラインから30 km より離れた等値線の長さ。線あり = その値を目印にしても前線ラインが引ける時刻の割合
使い方: PYTHONPATH=.:<このフォルダ> python3 kanto_wind_level_test.py <hourly.pkl> <stations.csv> <data> <data/trial> <間引き> <dir か noise>
  dir = 弱い風の向きをでたらめに変える(弱風を0にする案は動かないのが当たり前) / noise = すべての地点の風に誤差を足す(公平な比べ方)"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
import kanto_grid as K, kanto_front_line_mid as FL, kanto_middle_line as MD
from kanto_line_weight_test import raw
from kanto_profile_events import is_boso
from kanto_wind_scalar import con
WEAK, NS = 2.0, 4; H1 = pd.Timedelta('1h')
CASE = [('今: 1.0 m/s', 'raw', 1.0), ('0.5 m/s', 'raw', .5), ('1.5 m/s', 'raw', 1.5), ('2.0 m/s', 'raw', 2.0), ('3.0 m/s', 'raw', 3.0), ('暖気側の平均の半分', 'raw', 'half'), ('弱風を0にして1.0', 'zero', 1.0), ('弱風を0にして2.0', 'zero', 2.0), ('弱風を0にして1.5', 'zero', 1.5), ('弱風を弱めて1.0', 'soft', 1.0), ('弱風を弱めて1.5', 'soft', 1.5), ('3時間平均で1.0', 'mean', 1.0), ('3時間平均で2.0', 'mean', 2.0)]; MODE = 'dir'   # soft = 風速1 m/s 以下を0、3 m/s 以上をそのまま、間は (風速−1)/2 倍
def treat(S, how):
    if how == 'mean': return np.nanmean([s[0] for s in S], 0), np.nanmean([s[1] for s in S], 0)
    V, U = S[1]
    if how == 'soft': c = np.clip((np.hypot(V, U) - 1) / 2, 0, 1); return V * c, U * c
    w = (np.hypot(V, U) < WEAK) if how == 'zero' else np.zeros(len(V), bool); return np.where(w, 0, V), np.where(w, 0, U)
def shake(S, g):
    if MODE == 'noise': return [(V + g.normal(0, .7, len(V)), U + g.normal(0, .7, len(U))) for V, U in S]   # すべての地点に、成分ごとに標準偏差0.7 m/s の誤差
    o = []
    for V, U in S: s = np.hypot(V, U); a = g.uniform(0, 2 * np.pi, len(s)); w = s < WEAK; o.append((np.where(w, s * np.cos(a), V), np.where(w, s * np.sin(a), U)))
    return o
def one(z):
    t, ty = z; T = raw(t)[0]; S = [raw(t + h * H1)[1:] for h in (-1, 0, 1)]; F, V, U = (K.interp(MD.xy, a, MD.mask) for a in (T, *S[1])); FL.LEV = 1.0; L = [m for m in FL.lines(F, V, U, MD.THR, types=ty) if not is_boso(m['xy'])]; o = []
    if not L: return o
    m = L[0]; tr = cKDTree(m['xy']); near = lambda P: P[tr.query(P)[0] <= 30] if len(P) else P; fi = lambda Z, s: float(np.nanmean(FL.RI(FL.AX, Z, bounds_error=False)((m['xy'] + s * 20 * m['wn'])[:, ::-1]))); iso = near(con(F, (fi(F, -1) + fi(F, 1)) / 2)); sh = [shake(S, np.random.default_rng([t.year, t.month, t.day, t.hour, k])) for k in range(NS)]; memo = {}
    def field(k, how):
        if (k, how) not in memo: memo[k, how] = [K.interp(MD.xy, a, MD.mask) for a in treat(S if k < 0 else sh[k], how)]
        return memo[k, how]
    lin = lambda k, how, lv: (setattr(FL, 'LEV', lv), [q['xy'] for q in FL.lines(F, *field(k, how), MD.THR, types=m['ty']) if not is_boso(q['xy'])])[1]
    for n, how, lv0 in CASE:
        W = lambda k: field(k, how)[0] if m['ty'] == '南' else -field(k, how)[1]; lv = max(.5, fi(W(-1), 1) / 2) if lv0 == 'half' else lv0; C = con(W(-1), lv); P = near(C); D = lin(-1, how, lv); D = near(np.concatenate(D)) if D else np.empty((0, 2)); r = [t, m['ty'], n, lv, len(P) > 0, len(D) > 0, np.median(cKDTree(C).query(iso)[0]) if len(C) and len(iso) else np.nan, (tr.query(C)[0] > 30).sum() * FL.STEP if len(C) else 0]; mv, mx, ln, go = [], [], [], []
        for k in range(NS):
            Q = con(W(k), lv)
            if len(P): d = cKDTree(Q).query(P)[0] if len(Q) else np.full(len(P), 99.); mv.append(np.median(d)); mx.append(np.mean(d > 10))
            if len(D): E = lin(k, how, lv); go.append(not E); ln += [np.median(cKDTree(np.concatenate(E)).query(D)[0])] if E else []
        mean = lambda x: np.mean(x) if x else np.nan; o.append((*r, mean(mv), mean(mx), mean(ln), mean(go)))
    return o
if __name__ == '__main__':
    MODE = sys.argv[6]; MD.setup(*sys.argv[1:4]); X = pd.read_csv(f'{sys.argv[4]}/speed_spans.csv', parse_dates=['start', 'end']); H = [(t, e.ty) for e in X.itertuples() for t in pd.date_range(e.start, e.end, freq='h')][::int(sys.argv[5])]
    with Pool(2) as p: R = pd.DataFrame([r for o in p.imap_unordered(one, H, chunksize=4) for r in o], columns='t ty 案 値 等値線あり 線あり 等温線との差 余計な線 等値線の動き 10km超の割合 前線ラインの動き 前線ラインが消える'.split())
    print('時刻', len(H), '使えた', R.t.nunique()); od = [c[0] for c in CASE]
    for g, r in (('全部', R), ('南', R[R.ty == '南']), ('東', R[R.ty == '東'])): b = r.groupby('案'); print(g); print(pd.DataFrame({'値': b.値.median(), '線あり%': b.線あり.mean() * 100, '等温線との差': b.等温線との差.median(), '余計な線km': b.余計な線.mean(), '等値線の動き中央': b.等値線の動き.median(), '動き90%': b.等値線の動き.quantile(.9), '10km超%': b['10km超の割合'].mean() * 100, '前線ラインの動き': b.前線ラインの動き.median(), 'ライン90%': b.前線ラインの動き.quantile(.9), '消える%': b.前線ラインが消える.mean() * 100}).loc[od].round(1).to_string())
