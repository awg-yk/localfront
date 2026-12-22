"""総観規模の前線を天気図で確かめる前に、地上と上空の観測から「総観規模の前線らしさ」の手がかりを3つ数える(明瞭な前線226事例)。

先生の助言④(総観規模の前線を天気図やウィンドプロファイラで確かめて除く)のための下ごしらえ。手がかりだけで除外は決めず、
天気図で見る順番を決めるのに使う(海面気圧だけでは、局地前線と総観規模の前線をはっきり分けられなかったため)。

手がかり(どれも事例ごとに、はい/いいえ)
  A 気圧の谷の通過: 関東の平均の海面気圧が、事例の間(前後3時間を含む)のどこかから6時間で 4.1 hPa 以上上がる。
    4.1 hPa は 11〜3月の全時刻(16冬)の6時間の気圧変化の上位5%。寒冷前線や低気圧が通り過ぎた後は気圧が急に上がる。
    関東の平均 = 12の気象官署(水戸・つくば・宇都宮・前橋・熊谷・秩父・東京・銚子・千葉・勝浦・館山・横浜)の平均(9地点以上)。
    気圧の1日2回の上下(潮汐)は、月・時刻ごとの平均の形を引いて除く。
  B 寒気が海まで抜ける: 伊豆大島の風が北風(南北の成分が −1 m/s 以下)になった時刻が、事例の始まりから終わりの6時間後までに2時間以上。
    局地前線の寒気は関東平野にたまる薄い層なので、ふつう海の上の大島までは届かない。総観規模の寒冷前線は海まで抜ける。
  C 上空まで厚い北風: ウィンドプロファイラ(熊谷か水戸)で、地上から続く北風の層の上端が 1455 m 以上の時刻が事例の間に1時間以上。
    局地前線の寒気は 300〜600 m ほどの薄い層(Seino et al. 2003 など)。総観規模の寒気は 1.5 km より厚い。
    北風の層の上端 = 地上(アメダス)から上へ、南北の風が 0 以下の高さが続く一番上の高さ(kanto_wp_depth.py と同じ)。
    2013年までは高さの段が違うので、今の段の高さに補間した値を使う(make_viewer_data.load_wp)。
出力: <data>/slp_regional_hourly.csv(関東の平均の海面気圧、潮汐を除いた値)、synoptic_clues.csv、synoptic_clues.md
使い方: python3 kanto_synoptic_clues.py <hourly.pkl> <data>
"""
import sys, pickle
import numpy as np, pandas as pd
from make_viewer_data import load_wp

A = pickle.load(open(sys.argv[1], 'rb')); D = sys.argv[2]
h = pd.Timedelta('1h')
ST = ['水戸', 'つくば（館野）', '宇都宮', '前橋', '熊谷', '秩父', '東京', '銚子', '千葉', '勝浦', '館山', '横浜']
P = pd.read_csv(f'{D}/slp_hourly.csv.gz', parse_dates=['time'], index_col='time')[ST]
P = P[(P.index >= '2009-10-20') & (P.index < '2025-04-10')]
pm = P.mean(axis=1).where(P.notna().sum(axis=1) >= 9)
dev = pm - pm.rolling(25, center=True, min_periods=20).mean()
clim = dev.groupby([dev.index.month, dev.index.hour]).mean()
tide = pd.Series([clim.get((t.month, t.hour), 0.0) for t in pm.index], index=pm.index)
pa = pm - tide
pd.DataFrame({'p_mean': pm, 'tide': tide, 'p_notide': pa}).round(2).to_csv(f'{D}/slp_regional_hourly.csv')
r6 = pa.shift(-6, freq='h').reindex(pa.index) - pa
win = pa.index.month.isin([11, 12, 1, 2, 3]) & (pa.index >= '2009-11-01') & (pa.index < '2025-04-01')
RISE = round(float(r6[win].quantile(.95)), 1)

o = A['大島']; VO = (-o.ws * np.cos(np.radians(o.wd))).where(o.ws > 0, 0.0)

sp = pd.read_csv(f'{D}/events_226_judged.csv', parse_dates=['start', 'end'])
hours = set()
for r in sp.itertuples(): hours |= set(pd.date_range(r.start, r.end, freq='h'))
WP = load_wp(D, hours)
HS = [291 * k for k in range(1, 10)]
WV = WP.v.unstack('height_m')


def depth(t, st, stn):
    """北風の層の上端(m)。0 = 地上だけ、9999 = 2.6 km 以上まで北風。プロファイラの値が4段未満なら NaN。"""
    if (st, t) not in WV.index: return np.nan
    x = WV.loc[(st, t)].reindex(HS)
    if x.notna().sum() < 4: return np.nan
    a = A[stn]; ws, wd = a.ws.get(t, np.nan), a.wd.get(t, np.nan)
    top = 0.0
    for z, v in [(0, 0.0 if ws == 0 else -ws * np.cos(np.radians(wd)))] + [(z, x[z]) for z in HS]:
        if not np.isfinite(v): continue
        if v <= 0: top = z
        else: return top
    return 9999


R = []
for r in sp.itertuples():
    a, b = r.start, r.end
    rise = r6.loc[a - 3 * h:b + 3 * h].max()
    on = int((VO.loc[a:b + 6 * h] <= -1).sum())
    tt = pd.date_range(a, b, freq='h')
    dd = [max(np.nan_to_num(depth(t, 'kumagaya', '熊谷'), nan=-1), np.nan_to_num(depth(t, 'mito', '水戸'), nan=-1)) for t in tt]
    deep_t = [t for t, d in zip(tt, dd) if d >= 1455]
    dd = [d for d in dd if d >= 0]
    R.append(dict(event=r.event, start=a, end=b, dur=int((b - a) / h) + 1,
                  p_change=round(pa.get(b + 3 * h, np.nan) - pa.get(a - 3 * h, np.nan), 1), rise6=round(rise, 1),
                  oshima_north_h=on, wp_hours=len(dd), wp_deep_h=int(sum(d >= 1455 for d in dd)), wp_max=(max(dd) if dd else np.nan),
                  wp_deep_times=';'.join(t.strftime('%Y-%m-%d %H') for t in deep_t)))
R = pd.DataFrame(R)
R['A'] = R.rise6 >= RISE; R['B'] = R.oshima_north_h >= 2
R['C'] = np.where(R.wp_hours > 0, R.wp_deep_h >= 1, np.nan)
R['n_clues'] = R[['A', 'B']].sum(axis=1) + R.C.fillna(0).astype(int)
R.assign(start=R.start.dt.strftime('%Y-%m-%d %H'), end=R.end.dt.strftime('%Y-%m-%d %H')).to_csv(f'{D}/synoptic_clues.csv', index=False)

hasC = R.wp_hours > 0
M = ['# 総観規模の前線らしさの手がかり(明瞭な前線226事例)', '',
     f'A 気圧の谷の通過(6時間で {RISE} hPa 以上上がる。11〜3月の上位5%)、B 伊豆大島が2時間以上北風、C プロファイラで北風の層が 1455 m 以上。', '',
     '| | 事例 |', '|---|---|',
     f'| A | {int(R.A.sum())} |', f'| B | {int(R.B.sum())} |', f'| C(プロファイラのある {int(hasC.sum())} 事例のうち) | {int((R.C == 1).sum())} |', '']
M += ['手がかりの数ごとの事例数: ' + '、'.join(f'{k}個 {v}' for k, v in R.n_clues.value_counts().sort_index().items()), '',
      f'事例の前後(始まりの3時間前 → 終わりの3時間後)の気圧の変化: 中央値 {R.p_change.median():+.1f} hPa、下がった事例 {(R.p_change < 0).sum()}/{R.p_change.notna().sum()}。'
      '明瞭な前線の多くは、低気圧が近づいて気圧が下がる中で起きている。', '',
      '手がかりどうしの重なり(はい/いいえの組み合わせの事例数):', '',
      pd.crosstab(R.A, R.B).to_string(), '', pd.crosstab(R.A[hasC], R.C[hasC]).to_string(), '', pd.crosstab(R.B[hasC], R.C[hasC]).to_string(), '',
      '手がかりが2個以上の事例(天気図で先に見る):', '',
      R[R.n_clues >= 2][['event', 'start', 'end', 'dur', 'p_change', 'rise6', 'oshima_north_h', 'wp_deep_h', 'wp_max', 'n_clues']]
      .assign(start=lambda x: x.start.dt.strftime('%Y-%m-%d %H'), end=lambda x: x.end.dt.strftime('%m-%d %H')).to_string(index=False), '',
      '2023-12-15〜16(12/16 9時に総観規模の寒冷前線が千葉県を通った事例):', '',
      R[R.start.dt.strftime('%Y-%m-%d') == '2023-12-15'][['event', 'rise6', 'oshima_north_h', 'wp_deep_h', 'wp_max', 'n_clues']].to_string(index=False)]
open(f'{D}/synoptic_clues.md', 'w').write('\n'.join(M)); print('\n'.join(M))
