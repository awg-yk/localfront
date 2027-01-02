"""条件②の風の説明図(スライド m_pairwind。2027-01-02、ユーザーの依頼「②の風の条件がわかりにくいので、図を用いて説明」)。
実際の2地点の観測から、数える例3つ・数えない例3つを描く。位置は実際の方角、矢印は風の吹いていく向きと強さ。判定は kanto_pair_count.counted と同じであることを確かめてから書く。
あわせて、局地前線の事例の期間の中の 5 ℃以上の組を、数えるか・数えない理由ごとに数える
使い方: python3 explain_pair_wind.py <hourly.pkl> <地点.csv> <data> <出力html>"""
import sys, pickle
HP, SPT, D, OUT = sys.argv[1:5]; sys.argv = ['x', '', '', '', '', 'D']
import numpy as np, pandas as pd
import kanto_grid as K, kanto_pair_count as PC
from kanto_common import load_stations
EX = [('正面からぶつかる', '三浦', '横浜', '2012-03-17 10:00', '南風と北風が向き合う', 'ok'),
      ('弱い風に追いつく', '龍ケ崎', '土浦', '2019-02-04 02:00', '冷たい側の手前でせき止まる', 'ok'),
      ('低気圧性にすれ違う', '木更津', '横浜', '2020-02-17 04:00', '反対向きで、反時計回りのずれ', 'ok'),
      ('同じ向きで離れていく', '銚子', '鹿嶋', '2013-12-06 06:00', '冷たい側へ向かわない', 'apart'),
      ('離れていく', '横芝光', '茂原', '2016-02-20 20:00', '2地点の風が開いていく', 'apart'),
      ('暖かい側が海からの風でない', '鹿嶋', '鉾田', '2022-12-06 06:00', 'どちらも北寄りの風', 'warm')]
W16 = '北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split(); RED, BLUE, INK, HOT, COLD = '#B9471A', '#3A6EA5', '#14213D', '#C8321F', '#2F5D8A'
P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; I = pd.read_csv(f'{D}/pair_count.csv.gz', index_col='t', parse_dates=True).index; g = lambda k: np.array([P[n][k][~P[n].index.duplicated()].reindex(I).values for n in N], float).T
T, ws, wd = g('temp'), g('ws'), g('wd'); r = np.radians(wd); V, U = np.where(ws == 0, 0, -ws * np.cos(r)), np.where(ws == 0, 0, -ws * np.sin(r)); xy = np.asarray(K.station_xy(S, N), float); A, B = PC.net(S, N, xy); v, one, ok, h, c = PC.counted(T, V, U, xy, A, B); R = np.arange(len(I))[:, None]
why = np.where(ok, 'ok', np.where(one, 'apart', 'warm'))
X = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); X = X[X.excluded.isna()]; on = np.zeros(len(I), bool)
for e in X.itertuples(): on[(I >= e.start) & (I <= e.end)] = True
n = pd.Series(why[v & on[:, None]]).value_counts(); print(len(X), '事例の期間の 5 ℃以上の組(延べ)', n.sum(), n.to_dict(), (n / n.sum()).round(3).to_dict())


def arrow(x, y, dx, dy, w=5):
    L = np.hypot(dx, dy); ux, uy = dx / L, dy / L; bx, by = x + dx - ux * 13, y + dy - uy * 13; p = f'{x + dx:.1f},{y + dy:.1f} {bx - uy * 9:.1f},{by + ux * 9:.1f} {bx + uy * 9:.1f},{by - ux * 9:.1f}'
    return ''.join(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{k}" stroke-width="{w + q}"/><polygon points="{p}" fill="{k}" stroke="{k}" stroke-width="{q}"/>' for k, q in (('#FCFBF8', 2), (INK, 0)))


def card(title, a, b, t, cap, want):
    i = I.get_loc(pd.Timestamp(t)); ia, ib = ([m.split('（')[0] for m in N].index(z) for z in (a, b)); j = [k for k in range(len(A)) if {A[k], B[k]} == {ia, ib}][0]; assert v[i, j] and why[i, j] == want and h[i, j] == ia, (title, why[i, j], v[i, j])
    q = (xy[ib] - xy[ia]) / np.hypot(*(xy[ib] - xy[ia])); H = 60 if want == 'ok' else 48; pos = {ia: (80 - q[0] * H, 92 + q[1] * H), ib: (80 + q[0] * H, 92 - q[1] * H)}; col = RED if want == 'ok' else BLUE
    s = f'<line x1="{pos[ia][0]:.1f}" y1="{pos[ia][1]:.1f}" x2="{pos[ib][0]:.1f}" y2="{pos[ib][1]:.1f}" stroke="{col}" stroke-width="15" stroke-linecap="round"/>'; lab = ''
    for k, f in ((ia, HOT), (ib, COLD)):
        x, y = pos[k]; z = ws[i, k]; top = 98 if y > 92 else 8; calm = z <= .2; L = max(z * 8, 24) / max(z, .1); e = np.hypot(U[i, k], V[i, k])
        if not calm: s += arrow(x + U[i, k] / e * 15, y - V[i, k] / e * 15, U[i, k] * L, -V[i, k] * L)
        s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="{f}" stroke="#FFFFFF" stroke-width="3"/>'; lab += f'<p style="position:absolute;left:184px;top:{top}px;width:176px;margin:0;font-size:24px;line-height:32px;color:{f}"><b>{N[k].split("（")[0]} {T[i, k]:.1f} ℃</b><br>' + ('静穏' if calm else f'{W16[int(round(wd[i, k] / 22.5)) % 16]} {z:.1f} m/s') + '</p>'
        print(title, t, N[k], T[i, k], wd[i, k], z, '南風', round(V[i, k], 2), '東風', round(-U[i, k], 2))
    return f'<div class="card" style="box-sizing:border-box;width:392px;height:288px;flex:none;padding:12px 16px;border-color:{col}"><h3 style="font-size:26px;line-height:34px;margin:0 0 4px">{title}</h3><div style="position:relative;width:360px;height:184px"><svg style="position:absolute;left:0;top:0" width="184" height="184" viewBox="0 0 184 184" aria-label="{a}(暖かい側)と{b}(冷たい側)の位置と風の矢印">{s}</svg>{lab}</div><p style="font-size:24px;line-height:34px">{cap}</p></div>'


def ring(a, b, rad, col, w=22):
    p = lambda z: (200 + rad * np.sin(np.radians(z)), 160 - rad * np.cos(np.radians(z))); (x0, y0), (x1, y1) = p(a), p(b); return f'<path d="M{x0:.1f} {y0:.1f} A{rad} {rad} 0 {int(b - a > 180)} 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{col}" stroke-width="{w}"/>'


SO, EA = '#E08A3C', '#4F9A94'
rose = '<circle cx="200" cy="160" r="122" fill="#FCFBF8" stroke="#C9D1DA" stroke-width="2"/>' + ring(101.25, 258.75, 109, SO) + ring(11.25, 168.75, 84, EA) + ''.join(f'<line x1="200" y1="160" x2="{200 + 64 * np.sin(np.radians(z)):.1f}" y2="{160 - 64 * np.cos(np.radians(z)):.1f}" stroke="#C9D1DA" stroke-width="2"/>' for z in range(0, 360, 45)) + '<circle cx="200" cy="160" r="8" fill="#14213D"/>'
lb = lambda t, x, y, w=60, c='var(--dark)': f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;font-size:24px;line-height:32px;text-align:center;font-weight:700;color:{c}">{t}</p>'
cards = [card(*e) for e in EX]; row = lambda z: '<div style="display:flex;gap:20px">' + ''.join(z) + '</div>'; hd = lambda a, b, c, m: f'<h3 style="font-size:28px;line-height:36px;color:{c};margin:{m} 0 8px">{a}<span style="font-size:24px;font-weight:400;color:var(--body)">{b}</span></h3>'
pc = lambda k: f'{n[k] / n.sum():.0%}'
html = f'''<section id="m_pairwind">
<p class="eyebrow">条件② ・ 風の見方</p>
<h2 class="title" style="margin-bottom:24px">暖かい側の海からの風が、冷たい側の風と食い違う組を数える</h2>
<div class="row" style="gap:48px">
<div style="display:flex;flex-direction:column;width:400px;flex:none">
<h3 style="font-size:28px;line-height:36px;color:var(--dark);margin:0">海からの風 = 南か東の成分</h3>
<div style="position:relative;width:400px;height:322px"><svg style="position:absolute;left:0;top:0" width="400" height="322" viewBox="0 0 400 322" aria-label="風が吹いてくる方角の円。南風の成分があるのは東南東から西南西、東風の成分があるのは北北東から南南東。西から北は、どちらもない">{rose}</svg>{lb('北', 170, 4)}{lb('東', 326, 144, 50)}{lb('南', 170, 284)}{lb('西', 24, 144, 50)}</div>
<p style="font-size:24px;line-height:1.5;margin:8px 0 6px">円は、風が吹いてくる方角</p>
<p style="font-size:24px;line-height:1.5;margin:0 0 6px"><b style="color:#A85A12">橙: 南風の成分</b>(東南東〜西南西)</p>
<p style="font-size:24px;line-height:1.5;margin:0 0 14px"><b style="color:#2F706B">緑: 東風の成分</b>(北北東〜南南東)</p>
<p style="font-size:24px;line-height:1.5;margin:0"><b>暖かい側</b>に、どちらかの成分がある。冷たい側の風向は問わない</p>
<p class="cap" style="margin:22px 0 0"><b style="color:#C8321F">赤い丸</b> = 暖かい側、<b style="color:#2F5D8A">青い丸</b> = 冷たい側。矢印 = 風(実際の観測)</p>
</div>
<div style="display:flex;flex-direction:column;width:1216px;flex:none">
{hd('数える', ': 暖かい側に海からの風があり、2地点の風がぶつかるか、低気圧性にすれ違う', RED, '0')}
{row(cards[:3])}
{hd('数えない', ': 5 ℃以上違っても、風が当てはまらない', BLUE, '14px')}
{row(cards[3:])}
</div>
</div>
<aside>条件②の風の見方です。2段階で見ます。1つ目は、暖かい側の地点に海からの風があることです。2つ目は、その風が冷たい側の風と食い違うことです。
左の円は、風が吹いてくる方角です。南風の成分があるのは東南東から西南西の風、東風の成分があるのは北北東から南南東の風です。この成分がある風を、海からの風とみなします。西から北の風には、どちらの成分もありません。冷たい側は風が弱く、向きが定まらないことが多いので、風向は条件にしません。
右は、実際の2地点の例です。日時は、上の左から2012年3月17日10時、2019年2月4日2時、2020年2月17日4時、下の左から2013年12月6日6時、2016年2月20日20時、2022年12月6日6時です。赤い丸が暖かい側、青い丸が冷たい側、矢印が風の吹いていく向きです。6つとも、気温は5 ℃以上違います。
上の3つは数える組です。1つ目は、三浦の南風と横浜の北風が正面からぶつかっています。2つ目は、龍ケ崎の南南西の風が強く、その先の土浦は西南西の弱い風です。向きは近くても、強い風が弱い風に追いつくので、間に空気が集まります。これもぶつかるに入れます。3つ目は、木更津の南西の風と横浜の北北東の風が、反対向きにすれ違っています。低気圧の中心のまわりと同じ、反時計回りのずれなので、低気圧性と呼びます。
下の3つは数えない組です。1つ目は、銚子と鹿嶋のどちらも南西寄りの風です。鹿嶋は銚子の北西にありますが、銚子の風は東北東へ吹いていくので、鹿嶋の風とはぶつかっていません。銚子は前線がなくても周りより風が強いので、速さが違うだけでは前線と言えません。2つ目も、暖かい側の風が冷たい側から離れていきます。3つ目は、暖かい側も北風で、海からの風がありません。
質問されたら(どう計算しているか): 風を、2地点を結ぶ線に沿う成分と、直角な成分に分けます。線に沿って冷たい側へ向かう成分が、暖かい側で冷たい側より大きければ、ぶつかるとします。直角な成分が、暖かい側から冷たい側を見て、暖かい側で右向き、冷たい側で左向きか0なら、低気圧性にすれ違うとします。静穏は風0とします。ただし、冷たい側が静穏の組は、向きがないので、すれ違いには数えません。
質問されたら(どのくらい数えないのか): {len(X)}事例の期間に、5 ℃以上違う組は延べ{n.sum():,}組ありました。数える組が{pc('ok')}、暖かい側が海からの風でない組が{pc('warm')}、風が食い違わない組が{pc('apart')}です。
質問されたら(東風の例は): CADのように、東から暖かい風が入る場合です。2016年1月18日10時は、土浦が東北東の風5.2 m/sで10.8 ℃、下館が北の風8.4 m/sで1.2 ℃でした。土浦に東風の成分があり、下館の風とぶつかるので、数えます。
質問されたら(冷たい側の風向を問わないのはなぜか): 以前は、冷たい側に海からの風がないことも求めていました。しかし、冷たい側の弱い風がわずかに南寄りに振れるだけで、風がぶつかっている組まで落ちていました。外しても、目で確かめた局地前線は1つも減らず、以前にCAD型とした30事例のうち拾えるものは16から20に増えました。
質問されたら(弱点は何か): 同じ向きで速さだけが違う組も、冷たい側が風下にあれば数えます。海岸と内陸の風の強さの違いだけを拾うことがあるので、5 ℃以上の気温差と組み合わせて見ています。</aside>
</section>
'''
open(OUT, 'w').write(html)
