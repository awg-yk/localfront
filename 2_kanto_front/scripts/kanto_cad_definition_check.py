"""CAD の定義に、でき方の型(kanto_front_types.py)が合っているかを確かめる(2027-01-01、ユーザーが荒木 (2015)「Cold-Air Damming」天気 62, 545-547 を共有)。検出の条件には使わない。
荒木 (2015) の定義: 南北に連なる山地を西側に持つ海岸平野部で、気圧のリッジと北寄りの風を伴う冷気が強化されること(厚さは1 km 以下が多い。北に高気圧・南に低気圧のとき。数字の基準はない)。
  毎時、① リッジ: 前橋の海面気圧が銚子と高田より高い ② 北寄りの風: 前橋・熊谷の風の平均が北西〜北東寄り(南風成分 < 0) ③ 冷気: 前橋の温位が銚子より低い ④ 北が高気圧: 仙台の海面気圧が前橋より高く、前橋が大島より高い。期間の半分以上の時刻で満たすかを見る。
Sengoku ほか (2026) の基準: 熊谷が銚子と高田より高い / 曲がり具合が 平均−標準偏差 より小さい(負の値だけの平均と標準偏差) / 福島 > 熊谷 > 静岡 / 温位の曲がり具合が正 / 6時間以上、3時間未満の途切れはつなぐ。
  論文との違い: 高田の気温が手元にないので、温位は「熊谷が銚子より低い」で代える(熊谷・銚子の温位は海面気圧と気温から逆算)。平均と標準偏差は16冬の11〜3月から。
出力: <data>/cad_definition_check.csv と画面。使い方: python3 kanto_cad_definition_check.py <hourly.pkl> <data>"""
import sys, pickle
import numpy as np, pandas as pd
P = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]; rd = lambda f: pd.read_csv(f'{D}/{f}', parse_dates=['time'], index_col='time'); O = rd('cad_ohara_hourly.csv.gz'); S = rd('slp_hourly.csv.gz').join(rd('slp_hourly_surround.csv.gz'), how='outer').reindex(O.index)
a = lambda n, k: P[n][k][~P[n].index.duplicated()].reindex(O.index); v = lambda n: -a(n, 'ws') * np.cos(np.radians(a(n, 'wd')))
def th(n, z): T = a(n, 'temp') + 273.15; return T * (1000 / (S[n] * (1 - .0065 * z / (T + .0065 * z)) ** 5.257)) ** .2857
F = pd.DataFrame({'ridge': O.c2, 'north': (v('前橋') + v('熊谷')) / 2 < 0, 'cold': O.c3, 'high': (S['仙台'] > S['前橋']) & (S['前橋'] > S['大島'])}); F['all4'] = F.all(axis=1)
k, c, t = S['熊谷'], S['銚子'], S['高田']; q = (t - k) / 146.8 - (k - c) / 140.8; n = q[q < 0]; base = (k > c) & (k > t) & (S['福島'] > k) & (k > S['静岡']) & (th('熊谷', 30) < th('銚子', 20)); ok = base & (q < n.mean() - n.std())
def runs(m, lo): g = (m != m.shift()).cumsum(); return m & (m.groupby(g).transform('size') >= lo)
core = runs(ok, 6); g = (base != base.shift()).cumsum(); ext = base & core.groupby(g).transform('max'); g = (ext != ext.shift()).cumsum(); gap = ~ext & (ext.groupby(g).transform('size') < 3) & (g > 1); F['sengoku'] = ext | gap
s = F.sengoku; print('Sengoku の基準の CAD', int((s & ~s.shift(fill_value=False)).sum()), '事例 / 16冬、時刻', int(s.sum()))
T = pd.read_csv(f'{D}/front_types.csv').set_index('event'); E = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']).set_index('event'); o = []
for i in T.index:
    w = F[E.start[i]:E.end[i]]; o.append(dict(event=i, start=E.start[i], type=T.type[i], **w[['ridge', 'north', 'cold', 'high', 'all4']].mean().round(2), sengoku=int(w.sengoku.any()), confirmed=int(T.confirmed[i])))
R = pd.DataFrame(o); R.to_csv(f'{D}/cad_definition_check.csv', index=False); h = R.set_index('type')[['ridge', 'north', 'cold', 'high', 'all4']] >= .5; h['sengoku'] = R.sengoku.values > 0
print('期間の半分以上で満たす事例の数'); print(h.groupby(level=0).sum().assign(n=R.type.value_counts()).to_string()); e = R[R.type == '東風型']; print('東風型 4つそろう', e[e.all4 >= .5].event.tolist(), 'Sengoku', e[e.sengoku > 0].event.tolist()); z = R[R.type == 'CAD型']; print('CAD型 4つそろわない', z[z.all4 < .5][['event', 'start', 'ridge', 'north', 'cold', 'high', 'sengoku']].to_string())
