"""比べる用(採用していない。2026-12-30、ユーザー「ビューアに重ねる」): 「真ん中は F、両端は温度傾度」の案の線を、ビューアに紫で重ねる。
案の線(kanto_follow_pairs_line_test.py の「端 傾度」と同じ計算):
  真ん中  F ≥ 1 の領域で、ならす前の気温(観測地点では観測値)が、まわり20 kmの F で重みを付けた平均気温と同じになる所。50 km以上、5 ℃以上の組を1つ以上またぐ
  両端    最後にまたいだ隣どうしの組から、ドロネー三角形を1つずつ進み、温度傾度(気温差 ÷ 距離)の大きいほうの組をまたいで延ばす。またぐ組の上の F の最大が1未満になったら止める。最後に線に沿って10 kmでならす
  選び方  1時刻に1本。続く時刻の離れ20 km以内のつながりで、F の合計の和が最大(kanto_profile_runs.choose。今の線と同じ)
出力: <viewer>/ends.json = {No: [[印, [[経度×1000, 緯度×1000], …]] か 0, …(frames と同じ順)]}。印 0 = 案でも6時間以上続く時刻、1 = 線は引けるが、6時間以上続く期間の外
      events.json の局地前線の事例に gk = 1(案でも、期間の重なる事例がある)か 0
使い方: python3 make_viewer_ends.py <hourly.pkl> <地点.csv> <data> <viewer> <候補のキャッシュ.pkl>"""
import sys, os, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL, kanto_profile_runs as PR, kanto_profile_events as PE, kanto_gradient_line_test as GL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_weighted_line_test as WL, kanto_edge_cut_line_test as EC, kanto_follow_pairs_line_test as FP
CLS = {'stationary', 'middle', 'moving', 'none'}


def one(i):
    if np.isfinite(RT.C['T'][i]).sum() < 20 or np.isfinite(RT.C['V'][i]).sum() < 20: return []
    F, p, W = RM.fields(i)
    if not (W > 0).any() or np.isnan(p['T']).all(): return []
    Q = RM.cand(i, p, WL.center(p['T'], W, (20,)) - p['T'] + F[0]); o = []
    if not Q: return o
    fm, X = FP.on_pairs(p['h']); FP.GRAD = True
    for w, q in Q:
        r = FP.fin(FP.hybrid(EC.line(q), RT.C['T'][i], fm, X, p['h'], lambda k: fm[k] >= FL.FMIN, True)[0])
        if r is not None: o.append(dict(w=w, q=r))
    return o


def path(q): return np.c_[np.round((q[:, 0] / K.KX + 140) * 1000), np.round((q[:, 1] / K.KY + 36) * 1000)].astype(int).tolist()


if __name__ == '__main__':
    HP, SPT, D, VW, CP = sys.argv[1:6]; f = PR.flags(D); H = f.index; on = (f.sea_cho | f.sea_tat).values; pos = {t: i for i, t in enumerate(H)}; M = json.load(open(f'{VW}/events.json')); FT = {e['id']: [pd.Timestamp(q['t']) for q in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']] for e in M['events']}
    I = sorted(set(np.flatnonzero(on)) | {pos[t] for v in FT.values() for t in v if t in pos}); G = GL.setup(HP, SPT, H); RT.C = dict(xy=G['xy'], mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H = G['A'], G['B'], G['DS'], H; FP.setup()
    with Pool(4) as pool:
        if os.path.exists(CP): C = pickle.load(open(CP, 'rb'))
        else:
            C = [[] for _ in H]
            for i, r in zip(I, pool.imap(one, I, chunksize=24)): C[i] = r
            pickle.dump(C, open(CP, 'wb'))
        S = PR.choose(C, on, pool)
    z = pd.DataFrame([(v[1], i) for i, v in S.items() if v[2] == 1], columns=['ch', 'i']).groupby('ch').i.agg(['min', 'max']); z = z[z['max'] - z['min'] + 1 >= PE.MIN_H if hasattr(PE, 'MIN_H') else z['max'] - z['min'] + 1 >= 6]; E = [(H[a], H[b]) for a, b in z.values]; IN = {t for a, b in E for t in pd.date_range(a, b, freq='h')}; ov = lambda a, b: any(x <= b and y >= a for x, y in E)
    for e in M['events']:
        e.pop('gk', None)
        if e['cls'] in CLS: e['gk'] = int(ov(pd.Timestamp(e['start']), pd.Timestamp(e['end'])))
    at = lambda t: [int(t not in IN), path(C[pos[t]][S[pos[t]][0]]['q'])] if pos.get(t) in S else 0
    json.dump({k: [at(t) for t in v] for k, v in FT.items()}, open(f'{VW}/ends.json', 'w'), separators=(',', ':')); json.dump(M, open(f'{VW}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); kp = X[X.excluded.isna()]; cf = kp[kp.label.notna()]; n = lambda q: [ov(a, b) for a, b in zip(q.start, q.end)]
    print('①〜③が6時間以上', len(E), ' 今の事例', len(kp), 'のうち', sum(n(kp)), ' 確認済み', len(cf), 'のうち', sum(n(cf)), '落ちる', [int(k) for k, v in zip(cf.event, n(cf)) if not v], ' 今の一覧のどれにも重ならない', sum(not ((X.start <= b) & (X.end >= a)).any() for a, b in E))
