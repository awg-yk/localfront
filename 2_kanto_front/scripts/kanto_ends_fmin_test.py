"""試し(2026-12-30、ユーザー「やっぱり F>0 の条件でもう一度考え直したい」): 「真ん中は F、両端は温度傾度」の案(make_viewer_ends.py)で、F の下限を 1 から 0 に変えたとき。採用していない。
比べるもの: 事例の数、監視局での採点(線ぜんぶと、F が 0〜1 の部分だけ)、1時間の動き
使い方: python3 kanto_ends_fmin_test.py <hourly.pkl> <地点.csv> <data> <viewer> <F>0 の候補のキャッシュ.pkl> <F≥1 の候補のキャッシュ.pkl> <監視局のキャッシュ.pkl>"""
import sys, os, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_front_line as FL, kanto_profile_runs as PR, kanto_gradient_line_test as GL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_follow_pairs_line_test as FP, kanto_ends_order_test as OT, kanto_edge_cut_line_test as EC


def one(i): return OT.one(i, 1)[0]


def score(t):
    """(今の線, F ≥ 1 の案, F > 0 の案) の採点と、F > 0 の案の線の F 別の採点"""
    i = pos[t]; F, p, W = RM.fields(i); L = FL.lines(*F, 0, pick=RT.PK[t]); a = AI[t]; o = {}
    if not L: return None
    m = L[0]
    for k, q in (('今', m['xy']), *((k, LN[k][i]) for k in ('F≧1', 'F>0'))):
        q = np.asarray(q, float); v = EC.crossed(i, q, m)[0]; n = FL.normal(q, m['base']['xy'], m['base']['wn']); f = np.nan_to_num(p['h'](q[:, ::-1]), nan=-9); s = lambda z: RT.LW.sides(q[z], n[z], RT.AQ['T'][a], RT.AQ['V'][a], RT.AQ['U'][a]) if z.sum() >= 5 else (np.nan, np.nan)
        x, y = s(f > -99), s(f < 1); o[k] = dict(気温差=x[0], 風の差=x[1], 弱い所の気温差=y[0], 弱い所の風の差=y[1], 弱い所の割合=100 * np.mean(f < 1), 長さ=FL.length(q), 離れ=FL.away(m['xy'], q), 差のない組をまたぐ=100. * bool(len(v) and (v < 1).any()))
    return t, o


if __name__ == '__main__':
    HP, SPT, D, VW, C0, C1, AP = sys.argv[1:8]; f = PR.flags(D); H = f.index; on = (f.sea_cho | f.sea_tat).values; pos = {t: i for i, t in enumerate(H)}; M = json.load(open(f'{VW}/events.json')); FT = {pd.Timestamp(q['t']) for e in M['events'] for q in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']}
    I = sorted(set(np.flatnonzero(on)) | {pos[t] for t in FT if t in pos}); G = GL.setup(HP, SPT, H); RT.C = dict(xy=G['xy'], mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H, RT.PK = G['A'], G['B'], G['DS'], H, FL.picks(D); FP.setup(); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); kp = X[X.excluded.isna()]; cf = kp[kp.label.notna()]; LN = {}
    for nm, fm, cp in (('F≧1', 1.0, C1), ('F>0', 0.0, C0)):
        FL.FMIN = fm
        with Pool(4) as pool:
            if os.path.exists(cp): C = pickle.load(open(cp, 'rb'))
            else:
                C = [[] for _ in H]
                for i, r in zip(I, pool.imap(one, I, chunksize=24)): C[i] = r
                pickle.dump(C, open(cp, 'wb'))
            S = PR.choose(C, on, pool)
        z = pd.DataFrame([(v[1], i) for i, v in S.items() if v[2] == 1], columns=['ch', 'i']).groupby('ch').i.agg(['min', 'max']); E = [(H[a], H[b]) for a, b in z[z['max'] - z['min'] >= 5].values]; ov = lambda q: [any(x <= b and y >= a for x, y in E) for a, b in zip(q.start, q.end)]; LN[nm] = {i: C[i][v[0]]['q'] for i, v in S.items() if v[2] == 1}; ex = X[X.excluded.notna()]
        inh = [i for a, b in zip(kp.start, kp.end) for i in range(pos[a], pos[b] + 1) if on[i]]; print(nm, '事例', len(E), ' 268のうち', sum(ov(kp)), ' 確認済み55のうち', sum(ov(cf)), [int(e) for e, v in zip(cf.event, ov(cf)) if not v], ' 除いた32のうち', sum(ov(ex)), '/', len(ex), ' 新しい', sum(not ((X.start <= b) & (X.end >= a)).any() for a, b in E), ' 今の事例の時刻で線なし%', round(100 * np.mean([i not in LN[nm] for i in inh]), 1), ' 期間の中央値', np.median([(b - a) / pd.Timedelta('1h') + 1 for a, b in E]))
        w = [FL.away(LN[nm][i], LN[nm][i + 1]) for i in LN[nm] if i + 1 in LN[nm]]; print('   1時間の動き 中央値', np.median(w).round(2)); pickle.dump(E, open(cp + '.ev', 'wb'))
        for t in pd.date_range('2009-11-04 17:00', '2009-11-05 02:00', freq='h'):
            i = pos[t]; s = S.get(i); print('  ', t.hour, [f"{'*' if s and s[0] == k else ''}{FL.length(c['q']):.0f}km 東{c['q'][:, 0].min():.0f}〜{c['q'][:, 0].max():.0f} 北{c['q'][:, 1].min():.0f}〜{c['q'][:, 1].max():.0f}" for k, c in enumerate(C[i])], s and s[1:])
    FL.FMIN = 1.0; HA, RT.LW.AX, RT.AQ = pickle.load(open(AP, 'rb')); AI = {t: j for j, t in enumerate(HA)}
    J = [t for t in H[sorted(set(LN['F≧1']) & set(LN['F>0']))] if t in RT.PK and t in AI]; J = J[::max(1, len(J) // 700)]
    with Pool(4) as pool: R = [r for r in pool.imap(score, J, chunksize=10) if r]
    print('採点した時刻', len(R)); print(pd.DataFrame({k: pd.DataFrame([r[1][k] for r in R]).mean() for k in ('今', 'F≧1', 'F>0')}).round(2).T.to_string())
