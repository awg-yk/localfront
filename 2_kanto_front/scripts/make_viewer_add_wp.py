"""事例ビューアの既存の事例 JSON(ev_<No>.json)に、ウィンドプロファイラ(上空の風)を入れ直す。

make_viewer_data.py で作ったときに変換済みでなかった年(2009〜2019年)の上空の風を、ほかのデータ(気温・線など)を
作り直さずに追加する。上空の風の作り方は make_viewer_data.py と同じ(load_wp。2013年までの高さの段は補間)。
events.json の各事例の wp(上空の風があるか)も直す。ほかの項目と、追加した事例(900番台)はそのまま残す。
使い方: python3 make_viewer_add_wp.py <data> <viewer> [番号の範囲の上限(既定 900 未満)]
"""
import sys, json
import pandas as pd
import make_viewer_data as MV

D, O = sys.argv[1:3]; IDMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 900
meta = json.load(open(f'{O}/events.json'))
evs = [e for e in meta['events'] if e['id'] < IDMAX]
J = {e['id']: json.load(open(f'{O}/ev_{e["id"]}.json')) for e in evs}
allh = sorted({pd.Timestamp(f['t']) for j in J.values() for f in j['frames']})
WP = MV.load_wp(D, allh)
names = [x['n'] for x in meta['st']]; idx = {n: i for i, n in enumerate(names)}
n0 = sum(e.get('wp', 0) for e in evs); n1 = 0
for e in evs:
    j = J[e['id']]; hrs = [pd.Timestamp(f['t']) for f in j['frames']]; prof = {}
    for code, jp in MV.WPST:
        U, V = [], []
        for t in hrs:
            u_, v_ = [], []
            for h in MV.WPH:
                try: r = WP.loc[(code, h, t)]; u_.append(int(round(r.u * 10))); v_.append(int(round(r.v * 10)))
                except KeyError: u_.append(None); v_.append(None)
            U.append(u_); V.append(v_)
        if any(x is not None for row in U for x in row): prof[jp] = dict(k=idx[jp], u=U, v=V)
    j['prof'] = prof or None; j['ph'] = MV.WPH; e['wp'] = int(bool(prof)); n1 += e['wp']
    json.dump(MV.clean(j), open(f'{O}/ev_{e["id"]}.json', 'w'), separators=(',', ':'), allow_nan=False)
json.dump(meta, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(f'事例 {len(evs)}  上空の風のある事例 {n0} → {n1}')
