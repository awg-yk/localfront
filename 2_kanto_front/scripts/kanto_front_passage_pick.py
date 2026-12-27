"""【番号は300事例のときのもの。2026-12-27 に241事例の番号に振り直したので、このまま動かし直さない(対応は data/event_number_map_241.csv(no300 の列)。front_passage_pick.csv も以前の番号のまま)】
No.31〜300 で、総観規模の寒冷前線が期間の途中で関東に入る事例の、切る時刻を決めて event_front_passage.csv に加える(2026-12-26、ユーザーの依頼。No.1〜30 の7事例と同じ見方)。
1. 候補: 熊谷の約700〜1000 m が、前の n 時間は暖気移流か南寄りの風、後の n 時間は寒気移流(平均 −0.05 K/h 以下、半分以上の時刻で −0.05 未満)で1000 m の平均の風が西〜北(240〜30°、3 m/s 以上)に変わる事例。n = 6、なければ 4、3
2. 天気図: 候補の変わり目の前後の天気図(9時・21時。2022年10月以降は9時だけ)で、寒冷前線(低気圧の中心を含む)が関東を通ったものだけを残す(CHART。目で見た結果)
3. 時刻: 候補の時刻の2時間前から見て、寒気移流(−0.05 以下)で、3時間の平均も寒気移流、1000 m の風が西〜北に変わった最初の時刻。毎時の値と天気図から手で直したもの = HAND(理由つき)
入る前が6時間未満の事例は、kanto_event_select.py が外す(以前からの決まり)。
熊谷の上空の値が足りない78事例(期間の半分以上で値がない): 期間の前後の天気図をすべて目で見て、寒冷前線か低気圧が期間の前後に関東の近くを通るもの(27事例)は、前橋・熊谷・宇都宮・水戸・東京・銚子・館山・勝浦の地上の風と気温、水戸の上空の風(30事例で使える。同じ規則)も見て決めた = NOAIR(手で決めた。理由つき)。NOAIR にない事例は、期間の中では前線が入らない
出力: <data>/event_front_passage.csv(No.31〜300 の行を書き直す。77・183 と No.1〜30 は残す)、<data>/front_passage_pick.csv(候補すべてと判定)
使い方: python3 kanto_front_passage_pick.py <data>"""
import sys
import numpy as np, pandas as pd
from kanto_front_passage_kum import series
H = pd.Timedelta('1h'); C = -.05; KEEP = (77, 183)
CHART = [36, 39, 42, 45, 51, 54, 58, 63, 66, 68, 72, 73, 79, 97, 103, 104, 108, 109, 122, 131, 132, 139, 141, 142, 149, 150, 152, 162, 165, 166, 167, 168, 176, 184, 185, 187, 194, 196, 199, 204, 207, 210, 211, 214, 216, 219, 222, 226, 228, 238, 243, 245, 249, 254, 256, 259, 261, 270, 273, 275, 276, 280, 282, 288, 294, 299]
HAND = {68: ('2013-03-10 12:00', '9時の天気図では前線はまだ西。前橋が12時に北北西10 m/sに変わる'), 167: ('2018-03-05 16:00', 'ユーザーが以前に16〜22時を総観規模の前線と判定(以前の No.128)。寒気移流も16時から続く'), 184: ('2019-01-28 22:00', '1本目の寒冷前線は開始の前に抜けている。21時の天気図で2本目が関東の北にあり、1000 m の風が22時に西北西16 m/sに強まる'), 187: ('2019-02-07 20:00', '強い寒気移流は20時から。21時の天気図で前線が関東にある'), 219: ('2021-01-19 02:00', '21時の天気図では前線はまだ新潟付近。1000 m の風が02時に西14 m/sに強まる'), 249: ('2022-11-30 00:00', '1000 m の風が00時に西に変わり、東京は01時に北西の風')}
USER = {63: ('2013-01-25 11:00', '11時に寒冷前線が熊谷を通過'), 203: ('2020-02-13 07:00', '7時ごろに温暖前線が勝浦を通過'), 269: ('2023-11-24 09:00', '9時ごろに寒冷前線が入る')}   # ユーザーが天気図と風を見て決めた時刻(2026-12-26)
KEEP_U = {155: 'ユーザーが天気図で確認: 寒冷前線はまだ熊谷まで入っていない'}

NOAIR = {87: ('2014-01-26 09:00', '9時の天気図で寒冷前線が北関東にかかる。東京が09時に北の風、熊谷が10時に北西7 m/sに変わる'), 93: ('2014-03-05 18:00', '南岸の低気圧が21時の天気図で房総の東にある。館山が18時に北北西8 m/sに変わる。水戸の上空に同じ規則をあてても18時'), 169: ('2018-03-16 09:00', '9時の天気図で寒冷前線が北関東にかかる。前橋が09時に北7 m/s、宇都宮が北北東5 m/sに変わる'), 253: ('2023-01-14 16:00', '寒冷前線は1月14日9時に能登付近、15日9時に関東の南。水戸の上空に同じ規則をあてた時刻。銚子は14時に北西の風に変わる')}
UND2 = {292: '9時の天気図で停滞前線が関東のすぐ南にある', 293: '9時の天気図で停滞前線が関東のすぐ南にある'}


def pick(Z, u, v, s, e):
    A = Z.A; d = lambda x, y: np.degrees(np.arctan2(-x, -y)) % 360; w = lambda z: z >= 240 or z <= 30

    def st(t, a, b):
        k = slice(t + a * H, t + b * H); x, y, z = A[k], u[k], v[k]
        return None if x.notna().mean() < .6 or y.notna().mean() < .6 else (x.mean(), (x < C).mean(), y.mean(), z.mean())
    for n in (6, 4, 3):
        for t in pd.date_range(s + H, e, freq='h'):
            a, b = st(t, 0, n - 1), st(t, -n, -1)
            if a and b and a[0] <= C and a[1] >= .5 and w(d(a[2], a[3])) and np.hypot(a[2], a[3]) >= 3 and (b[0] > 0 or b[3] > 0): break
        else: continue
        for q in pd.date_range(max(t - 2 * H, s), e + 6 * H, freq='h'):
            k = slice(q, q + 2 * H); a = A[k]
            if a.notna().sum() >= 2 and a.mean() <= C and A.get(q, np.nan) <= C and u[q] == u[q] and w(d(u[q], v[q])) and w(d(u[k].mean(), v[k].mean())): return True, q
        return True, pd.NaT
    return False, pd.NaT


if __name__ == '__main__':
    D = sys.argv[1]; Z = series(D); P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); u, v = (P[f'kum_{c}900'].reindex(Z.index) for c in 'uv')
    E = pd.read_csv(f'{D}/profile_events.csv', parse_dates=['start', 'end']).rename(columns=dict(no='event')); o = []
    for r in E[E.event <= 300].itertuples():
        c, t = pick(Z, u, v, r.start, r.end)
        if r.event <= 30 or r.event in KEEP: o.append((r.event, r.start, r.end, c, t, '記録済み(手で決めた)', '')); continue
        if r.event in HAND: t, why = pd.Timestamp(HAND[r.event][0]), HAND[r.event][1]
        else: why = ''
        x = Z.loc[r.start:r.end].A.notna().mean() if c or r.event in CHART else 1
        if r.event in USER: t, why = pd.Timestamp(USER[r.event][0]), USER[r.event][1]; k = '切る' if (t - r.start) / H >= 6 else '外す(入る前が6時間未満)'
        elif r.event in NOAIR: t, why = pd.Timestamp(NOAIR[r.event][0]), NOAIR[r.event][1]; k = '切る' if (t - r.start) / H >= 6 else '外す(入る前が6時間未満)'
        elif not c: k = '変わらない' if Z.loc[r.start:r.end].A.notna().mean() >= .5 else '判断できない(目視)' if r.event in UND2 else '上空の値が足りない(天気図と地上の風で、前線は期間の中に入らない)'; why = UND2.get(r.event, '')
        elif r.event in KEEP_U: t, k, why = pd.NaT, '切らない(ユーザーが確認)', KEEP_U[r.event]
        elif r.event not in CHART: k = '天気図で寒冷前線が通らない'
        elif t != t or t > r.end: k = '前線が入るのは期間の後'
        else: k = '切る' if (t - r.start) / H >= 6 else '外す(入る前が6時間未満)'
        o.append((r.event, r.start, r.end, c, t, k, why))
    F = pd.DataFrame(o, columns='event start end cand front_in result note'.split()); F['before'] = (F.front_in - F.start) / H; assert set(CHART) <= set(F[F.cand].event); F.to_csv(f'{D}/front_passage_pick.csv', index=False)
    Q = pd.read_csv(f'{D}/event_front_passage.csv'); Q = Q[(Q.event <= 30) | Q.event.isin(KEEP)]; N = F[F.result.str.startswith(('切る', '外す'))]
    N = pd.DataFrame(dict(event=N.event, front_in=N.front_in.dt.strftime('%Y-%m-%d %H:%M'), note=[f'ユーザーが天気図と風を見て決めた。{w}' if e in USER else f'熊谷の上空の値が足りないので、天気図と地上の風で決めた。{w}' if e in NOAIR else '熊谷の約700〜1000 mが寒気移流に変わり1000 mの風が西〜北に変わった時刻(天気図で寒冷前線の通過を確認)' + (f'。{w}' if w else '') for e, w in zip(N.event, N.note)]))
    pd.concat([Q, N]).sort_values('event').to_csv(f'{D}/event_front_passage.csv', index=False)
    G = F[(F.event > 30) & ~F.event.isin(KEEP)]; print(len(G), G.result.value_counts().to_dict())
    for k in ('切る', '外す(入る前が6時間未満)', '前線が入るのは期間の後', '切らない(ユーザーが確認)', '判断できない(目視)'): q = G[G.result == k]; print(k, len(q)); print('  ' + '\n  '.join(f'{r.event} {r.start:%Y-%m-%d %H}〜{r.end:%d %H} ' + (f' → {r.front_in:%d %H} 前{r.before:.0f}' if r.front_in == r.front_in else '') for r in q.itertuples()))
    print('上空の値が足りない', G[G.result.str.startswith('上空の値が足りない')].event.tolist())
