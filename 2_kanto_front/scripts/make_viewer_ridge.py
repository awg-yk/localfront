"""比べる用(採用していない。2026-12-29、ユーザーの希望「先ほどの案で見比べたい」): 「気温 = 温度傾度の極大に線を引く / 風 = その線をはさんで低気圧性に変わるかを確かめる」案の線を、ビューアに紫で重ねる。
案の条件(kanto_gradient_line_test.py): 海からの風の時刻に、温度傾度の極大の線(50 km 以上。温度傾度の下限なし。位置の寄せなし)のうち、隣どうしの2地点の1組以上が 5 ℃ 以上で、低気圧性(風速込み cyc か風向だけ cyd のどちらかが正)のもの。1時刻に1本(温度傾度の平均 × 長さの和が最大、続く時刻の離れ20 km 以内)。6時間以上。
出力: <viewer>/ridge.json = {No: [[印, [[経度×1000, 緯度×1000], …]] か 0, …(frames と同じ順)]}
        印 0 = 案の事例の時刻の線 / 1 = 条件は満たすが、6時間続かないか、選ばれた線とつながらない / 2 = 低気圧性でない / 3 = 5 ℃以上の組と交わらない(1〜3 は、案の線が選ばれない時刻だけ。印の小さい順、同じなら温度傾度の合計が大きい線)
      events.json: 局地前線の事例に gk = 1(案でも事例になる)か 0。案だけの事例(局地前線・人などが外した事例の、どちらにも重ならない)を cls = plan、番号 2001〜 で加える(前に加えたものは作り直す)
使い方: python3 make_viewer_ridge.py <hourly.pkl> <地点.csv> <data> <viewer> <候補.pkl(kanto_gradient_line_test.py の出力)>"""
import sys, json, pickle, glob, os
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_profile_runs as PR, kanto_profile_events as PE, make_viewer_data as MV, make_viewer_events as ME
CLS = {'stationary', 'middle', 'moving', 'none'}


def state(m): return 3 if m['n5'] < 1 else 1 if m['cyc'] > 0 or m['cyd'] > 0 else 2


def path(m): q = m['q']; return np.c_[np.round((q[:, 0] / K.KX + 140) * 1000), np.round((q[:, 1] / K.KY + 36) * 1000)].astype(int).tolist()


if __name__ == '__main__':
    HP, SPT, D, VW, CP = sys.argv[1:6]; f = PR.flags(D); H = f.index; C0 = pickle.load(open(CP, 'rb')); C = [[m for m in r if state(m) == 1] for r in C0]; X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end'])
    with Pool(3) as p: R = {i: v for i, v in PR.choose(C, (f.sea_cho | f.sea_tat).values, p).items() if v[2] == 1}
    z = pd.Series(0, H); z.iloc[list(R)] = [v[1] for v in R.values()]; E = PE.detect(z); IN = {t for a, b in zip(E.start, E.end) for t in pd.date_range(a, b, freq='h')}; ov = lambda Q, a, b: bool(((Q.start <= b) & (Q.end >= a)).any())
    M = json.load(open(f'{VW}/events.json')); [os.remove(q) for q in glob.glob(f'{VW}/ev_2[0-9][0-9][0-9].json')]; M['events'] = [e for e in M['events'] if e['cls'] != 'plan']
    for e in M['events']:
        e.pop('gk', None)
        if e['cls'] in CLS: e['gk'] = int(ov(E, pd.Timestamp(e['start']), pd.Timestamp(e['end'])))
    J = [dict(id=2001 + k, start=a, end=b, cls='plan', act=None) for k, (a, b) in enumerate((a, b) for a, b in zip(E.start, E.end) if not ov(X, a, b))]; MV.PICK.update(MV.FL.picks(D)); ME.write(J, M, {}, PR.threshold(D), HP, SPT, D, VW); M['events'] += J
    json.dump(M, open(f'{VW}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); pos = {t: i for i, t in enumerate(H)}

    def at(t):
        i = pos.get(t); r = C0[i] if i is not None else []
        if not r: return 0
        if i in R: return [0 if t in IN else 1, path(C[i][R[i][0]])]
        m = min(r, key=lambda m: (state(m), -m['w'])); return [state(m), path(m)]
    o = {e['id']: [at(pd.Timestamp(q['t'])) for q in json.load(open(f"{VW}/ev_{e['id']}.json"))['frames']] for e in M['events']}; json.dump(o, open(f'{VW}/ridge.json', 'w'), separators=(',', ':'))
    k = [e['gk'] for e in M['events'] if 'gk' in e]; print('案の事例', len(E), ' 今の事例のうち案でも', sum(k), ' 案では外れる', len(k) - sum(k), ' 案だけ', len(J), ' 印の数', pd.Series([v[0] if v else -1 for r in o.values() for v in r]).value_counts().sort_index().to_dict())
