"""格子ごと・事例ごとの移動速度と、暖気移流・停滞・寒気移流の分類(2026-12-22 にユーザーが決めた分け方)。

1. 前線の線の点ごとの速度(3時間の移動、speed_points_w3.csv.gz)を、0.05°の格子 × 事例 × 時刻でまとめる(中央値)。
2. 格子 × 事例ごとに、その事例の線がその格子を通った時刻の中央値を、その格子でのその事例の移動速度 v とする(正 = 冷たい側へ)。
3. v ≥ +2 km/h は暖気移流(adv)、v ≤ −2 km/h は寒気移流(ret)、その間は停滞(stall)。
   1つの格子で1事例は必ずどれか1つに入る。同じ格子を行って戻った事例は、差し引きで小さくなれば停滞になる(停滞の約13%)。
"""
import numpy as np, pandas as pd
V0 = 2.0                                     # 停滞とみなす速さの上限 [km/h]
TYPES = ('adv', 'stall', 'ret')
JP = dict(adv='暖気移流(冷たい側へ)', stall='停滞(2 km/h 未満)', ret='寒気移流(暖かい側へ)')
REG = {'関東全体': lambda d: d.lat > 0, '36.0°N以北': lambda d: d.lat >= 36.0, '埼玉・東京の北部': lambda d: (d.lat >= 35.75) & (d.lat < 36.0) & (d.lon < 140.0),
       '東京湾の北岸〜千葉県北西部': lambda d: (d.lat >= 35.55) & (d.lat < 35.75) & (d.lon >= 139.75) & (d.lon < 140.2), '東京・神奈川': lambda d: (d.lat >= 35.3) & (d.lat < 35.75) & (d.lon < 139.75),
       '千葉県東部・九十九里': lambda d: (d.lat >= 35.3) & (d.lat < 35.9) & (d.lon >= 140.2), '房総半島の南部': lambda d: d.lat < 35.3}


def cell_events(data):
    """1行 = 格子 × 事例。lat, lon は格子の中心、v は移動速度 [km/h]、n は通った時刻の数、type は分類。"""
    P = pd.read_csv(f'{data}/speed_points_w3.csv.gz')
    P['lat'] = (np.round(P.lat / 0.05) * 0.05).round(2); P['lon'] = (np.round(P.lon / 0.05) * 0.05).round(2)
    s = P.groupby(['lat', 'lon', 'event', 't']).v.median().reset_index()
    c = s.groupby(['lat', 'lon', 'event']).v.agg(v='median', n='size').reset_index()
    c['type'] = np.where(c.v >= V0, 'adv', np.where(c.v <= -V0, 'ret', 'stall')); return c


def region_speed(C, ty, f):
    """地域ごとの速さ: 事例ごとに地域の中の格子の中央値 → 事例の Series(|v|)"""
    return C[(C.type == ty) & f(C)].groupby('event').v.median().abs()
