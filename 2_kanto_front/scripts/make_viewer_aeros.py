"""ビューアの「監視局」の表示用に、大気汚染の常時監視局(AEROS、確定値)の気温・風・汚染物質(NO2・NO・OX・OX+NO2・CO・非メタン炭化水素・メタン・SPM・PM2.5・SO2)を、事例ごとに aq_<No>.json にする。見るためだけで、検出の条件には使わない。
値は正時をはさむ2時間の平均(「t時」と「t+1時」。aeros_load.py を参照)。局は標高200 m以下で、地図の範囲内のもの。データのある冬の事例だけ作り、events.json に aq = 1 を付ける。
形: st = [局名, 経度, 緯度]、v = {項目: [局の番号, 時刻ごとの値]}。気温・風速・CO は0.1単位、炭化水素は0.01単位の整数、風向は度、ほかの濃度は整数。
使い方: python3 make_viewer_aeros.py <viewer> <出力フォルダ> <aeros_load の出力.pkl> [ほかの年度.pkl ...]。そのあと pack_viewer.py に出力フォルダを渡す。"""
import sys, json, os
import numpy as np, pandas as pd
V, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True); M = json.load(open(f'{V}/events.json')); E = {e['id']: e for e in M['events']}; tot = 0; done = set()
for p in sys.argv[3:]:
    Q = pd.read_pickle(p); S = Q['st']; S = S[(S.alt.fillna(0) <= 200) & S.lon.between(139, 141) & S.lat.between(34.9, 37.2)]; r = np.radians(Q['WD'].where(Q['WD'] <= 16) * 22.5); c = Q['WD'] == 17; X = {k: Q[k].clip(lower=0) if k != 'TEMP' else Q[k] for k in ('TEMP', 'NO2', 'NO', 'OX', 'CO', 'NMHC', 'CH4', 'SPM', 'PM25', 'SO2')}; b = X['OX'].columns.intersection(X['NO2'].columns); X['PO'] = X['OX'][b] + X['NO2'][b]; X['U'], X['V'] = (-Q['WS'] * np.sin(r)).where(~c, 0), (-Q['WS'] * np.cos(r)).where(~c, 0)
    X = {k: ((x + x.shift(-1)) / 2)[[s for s in x.columns if s in S.index]] for k, x in X.items()}; T0, T1 = X['TEMP'].index[0], X['TEMP'].index[-2]; no = {s: i for i, s in enumerate(S.index)}
    X['WS'], X['WD'] = np.hypot(X['U'], X['V']) * 10, np.degrees(np.arctan2(-X['U'], -X['V'])) % 360; X.update({k: X[k] * f for k, f in (('TEMP', 10), ('CO', 10), ('NMHC', 100), ('CH4', 100))}); del X['U'], X['V']; st = [[a, round(b, 4), round(d, 4)] for a, b, d in zip(S['name'], S.lon, S.lat)]
    for i in E:
        t = pd.DatetimeIndex([f['t'] for f in json.load(open(f'{V}/ev_{i}.json'))['frames']])
        if t[0] < T0 or t[-1] > T1: continue
        v = {}
        for k, x in X.items(): z = x.reindex(t); z = z.dropna(axis=1, how='all'); v[k] = [[no[s] for s in z.columns], [[None if q != q else int(round(q)) for q in row] for row in z.values.tolist()]]
        if not v['TEMP'][0]: continue
        json.dump(dict(st=st, v=v), open(f'{O}/aq_{i}.json', 'w'), ensure_ascii=False, separators=(',', ':')); tot += os.path.getsize(f'{O}/aq_{i}.json'); done.add(i)
for i, e in E.items(): e.pop('aq', None); e.update(aq=1) if os.path.exists(f'{O}/aq_{i}.json') else None
json.dump(M, open(f'{V}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); print(len(done), '事例', round(tot / 1e6, 1), 'MB', sorted(done))
