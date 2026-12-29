"""ビューアの事例を、採用した条件の事例(event_exclusions.csv。解析に使う事例 + 人の判定で外した事例)と、論文の方法の CAD(85事例、番号1001〜)で作り直す。
毎時のコマは make_viewer_data.py の frame(黒い太線 = 線に沿った前線形成関数の合計が大きい等温線。前後の線との離れが20 km以内(kanto_profile_runs.py)。前線形成関数が1 ℃/100 km/時以上・50 km以上の部分)。背景の地図・地点・格子は今の events.json のものを使う。
印: cls = 停滞・中間・移動(speed_events.csv)、分類外(速度が3時間分ない)、ex(外した。理由 ex)、cadoh(論文の CAD)。cad・cadp = CAD と重なる。ct = 熊谷の冷気層が厚い事例の型(1 CAD型、3 冬型など)。nowp = 熊谷の上空の観測がなく、総観規模の前線の形かどうか判定できない。
  ad = 条件を変える前の一覧(5つ目の引数。外したものを含む)のどの事例とも重ならない、今回加わった事例。
  rm = 条件を変える前の一覧にあって、今の条件でなくなった事例(6つ目の引数の表 event, start, end, why。理由 ex = why)。
使い方: python3 make_viewer_events.py <hourly.pkl> <stations.csv> <data> <viewer> [前の event_exclusions.csv(- なら使わない) [なくなった事例の表]]   (次に make_viewer_add_slp.py)"""
import sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, make_viewer_data as MV
from kanto_profile_runs import threshold


def write(J, M, sp, THR, PK, SC, D, O):
    """事例 J(id・start・end)の毎時のコマを ev_<No>.json に書き、J に上空の風の有無と時間を入れる"""
    one = pd.Timedelta('1h')
    H = [pd.date_range(e['start'] - MV.PAD * one, e['end'] + MV.PAD * one, freq='h') for e in J]; allh = sorted({t for x in H for t in x}); print('事例', len(J), '時刻', len(allh), flush=True)
    with Pool(4, initializer=MV.init, initargs=(PK, SC, THR, THR)) as p: fr = dict(zip(allh, p.map(MV.frame, allh, chunksize=8)))
    WP = MV.load_wp(D, allh); wu, wv = WP.u.to_dict(), WP.v.to_dict(); idx = {s['n']: i for i, s in enumerate(M['st'])}
    for e, hrs in zip(J, H):
        fs = [dict(fr[t], v=sp.get((e['id'], t)), **{'in': int(e['start'] <= t <= e['end'])}) for t in hrs]; prof = {}
        for code, jp in MV.WPST:
            g = lambda w: [[int(round(w[(code, z, t)] * 10)) if (code, z, t) in w else None for z in MV.WPH] for t in hrs]
            U, V_ = g(wu), g(wv)
            if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V_)
        json.dump(MV.clean(dict(id=e['id'], frames=fs, prof=prof or None, ph=MV.WPH)), open(f'{O}/ev_{e["id"]}.json', 'w'), separators=(',', ':'), allow_nan=False)
        e.update(wp=int(bool(prof)), dur=int((e['end'] - e['start']) / one) + 1, start=f"{e['start']:%Y-%m-%d %H:%M}", end=f"{e['end']:%Y-%m-%d %H:%M}")


if __name__ == '__main__':
    PK, SC, D, O = sys.argv[1:5]; THR = threshold(D); MV.PICK.update(MV.FL.picks(D)); X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); V = pd.read_csv(f'{D}/speed_events.csv').set_index('event')
    C = pd.read_csv(f'{D}/cad_ohara_events.csv'); C = C.assign(start=pd.to_datetime(C.start, format='%Y-%m-%d %H'), end=pd.to_datetime(C.end, format='%Y-%m-%d %H')); sh = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); sh = sh[sh.speed.notna()].sort_values(['event', 't']); sh['v3'] = sh.groupby('event').speed.transform(lambda x: x.rolling(3, center=True, min_periods=2).mean()); sp = {(e, t): round(float(v), 1) for e, t, v in zip(sh.event, sh.t, sh.v3)}
    J = []
    for r in X.itertuples():
        e = dict(id=int(r.event), start=r.start, end=r.end, cls=V['class'].get(r.event, 'none'), act=round(float(V.activity[r.event]), 1) if r.event in V.index else None); c = C[(C.start <= r.end) & (C.end >= r.start)]
        if isinstance(r.excluded, str): e.update(cls='ex', ex=r.excluded)
        if len(c): e.update(cad=True, cadp='、'.join(f'{q.start:%m/%d %H}時〜{q.end:%m/%d %H}時' for q in c.itertuples()))
        if r.nowp: e['nowp'] = 1
        if r.ctype: e['ct'] = int(r.ctype)
        J.append(e)
    if len(sys.argv) > 5 and sys.argv[5] != "-":
        B = pd.read_csv(sys.argv[5], parse_dates=['start', 'end'])
        for e in J:
            if e['cls'] != 'ex' and not ((B.start <= e['end']) & (B.end >= e['start'])).any(): e['ad'] = 1
    if len(sys.argv) > 6:
        for r in pd.read_csv(sys.argv[6], parse_dates=['start', 'end']).itertuples(): J.append(dict(id=int(r.event), start=r.start, end=r.end, cls='rm', act=None, ex=r.why))
    F = X[X.excluded.isna()]
    for i, r in enumerate(C.itertuples()): J.append(dict(id=1001 + i, start=r.start, end=r.end, cls='cadoh', act=None, fr=F.event[(F.start <= r.end) & (F.end >= r.start)].tolist()))
    M = json.load(open(f'{O}/events.json')); write(J, M, sp, THR, PK, SC, D, O)
    M['events'] = J; M['thr'] = round(THR, 1)
    for k in ('thrw', 'thr_ewwarm'): M.pop(k, None)
    json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); q = pd.DataFrame(J); print(q.cls.value_counts().to_dict(), {k: int(q[k].notna().sum()) for k in ('cad', 'ad', 'nowp') if k in q}, 'CAD のうち前線と重なる', int(q.fr.map(lambda x: isinstance(x, list) and len(x) > 0).sum()))
