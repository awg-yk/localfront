"""閾値(風向差 × 急変後風速)の感度解析。

使い方: python3 threshold.py <データフォルダ(out/data)> [<PNG出力先>]

目的: 急変の閾値(風向差・急変後の風速)を変えると、事例数や事例の性質がどう変わるかを調べる。
    風向差 DIFFS = 30,45,...,120° と 急変後風速 WSS = 2,...,8 m/s の全組み合わせで事例を抽出し直し、
    各組み合わせについて次を計算する。
        n / per_year  : 事例数、年あたりの件数
        cool_enrich   : 気温が1℃以上下がった事例の割合 ÷ 全時刻で同じ変化が起きる割合(偶然の何倍か)
        abs_dT        : 気温変化の絶対値の平均(℃)
        rain_enrich   : 前後約1時間に降水がある事例の割合 ÷ 全時刻で降水がある割合(気候値の何倍か)
        sw_after      : 急変後の風向が南南西〜西南西(202.5〜247.5°)の事例の割合(%)
        n_after, e_after : 急変後が北寄り(315°〜45°)/ 東寄り(45°〜135°)の事例の割合(%)
    急変の判定は detect.py と同じ(n=3点の前後の窓、1時間以内の候補は1事例にまとめる)だが、
    閾値を何通りも試すため、ベクトル化して高速に計算している。
出力: threshold_grid.csv(全組み合わせの数値)、threshold_sensitivity.png(ヒートマップ)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detect import angdiff

O = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
N = 3                                  # 前後の窓の点数(3点=30分)
MIN_BEFORE_WS = 0.0                    # 急変前の平均風速の下限(m/s)。detect.py の既定値と同じ(0=条件なし)
DIFFS = [30, 45, 60, 75, 90, 105, 120]   # 試す風向差の閾値(度)
WSS = [2, 3, 4, 5, 6, 7, 8]              # 試す急変後風速の閾値(m/s)


def prep(df):
    """閾値に依らない量を、全時刻について一度だけ計算しておく。

    各時刻 i を「後の窓の最初の点」とみなし、次の量を配列で返す(欠測のある窓は NaN)。
        bd, ad : 前の窓・後の窓の平均風向(ベクトル平均、度)
        aws    : 後の窓の平均風速
        bws    : 前の窓の平均風速(detect.py の任意条件。既定の 0 では条件なし)
        dmin   : 「後の窓の各点と前の平均風向の差」の最小値 と 「前後の平均風向の差」 の小さいほう
                 → これが閾値以上なら、detect.py の条件1・2を同時に満たす
        dtemp  : 気温変化(後30分平均 - 前30分平均)
        rain   : 前60分〜後60分(i-6〜i+5)に降水があるか
    """
    th = np.deg2rad(df.wdir.values)
    s = pd.DataFrame({'x': np.cos(th), 'y': np.sin(th), 'ws': df.ws.values}, index=df.index)
    r = s.rolling(N, min_periods=N).mean()
    bd = np.rad2deg(np.arctan2(r.y.shift(1), r.x.shift(1))) % 360               # 前の窓 [i-3, i-1]
    ad = np.rad2deg(np.arctan2(r.y.shift(-(N - 1)), r.x.shift(-(N - 1)))) % 360   # 後の窓 [i, i+2]
    aws = r.ws.shift(-(N - 1)).values
    bws = r.ws.shift(1).values
    wd = df.wdir
    # 後の窓の各点(i, i+1, i+2)の風向が、前の平均風向からどれだけ離れているか
    dpt = np.vstack([angdiff(wd.shift(-k).values, bd.values) for k in range(N)])
    dpt_min = dpt.min(axis=0)                       # 3点のうち最小の離れ具合
    dmean = angdiff(ad.values, bd.values)           # 前後の平均風向の差
    tr = df.temp.rolling(N, min_periods=N).mean()
    dtemp = (tr.shift(-(N - 1)) - tr.shift(1)).values
    rain = (df.rain > 0).astype(float)
    rsum = rain.rolling(12, min_periods=1).sum().shift(-5).values    # 窓 i-6〜i+5 の降水ありの点数
    return dict(bd=bd.values, ad=ad.values, aws=aws, bws=bws, dmin=np.fmin(dpt_min, dmean), dtemp=dtemp,
                rain=rsum > 0, n=len(df), years=(df.index[-1] - df.index[0]).days / 365.25)


def events(P, dmin, ws, gap=6):
    """閾値(風向差 dmin、風速 ws)を満たす時刻を候補とし、gap 点以内の候補を1事例にまとめて
    各事例の開始点(最初の候補)の番号を返す。"""
    ok = (P['dmin'] >= dmin) & (P['aws'] >= ws) & (P['bws'] >= MIN_BEFORE_WS)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return idx
    first = np.r_[True, np.diff(idx) > gap]      # 直前の候補から gap 点を超えて離れたものが事例の先頭
    return idx[first]


res = []
for name in ['haneda', 'narita']:
    df = pd.read_pickle(f'{O}/{name}_clean.pkl'); P = prep(df)
    dt = P['dtemp']; valid = ~np.isnan(dt)
    # 比較の基準(偶然・気候値): 全時刻で見たときの割合
    base_cool = np.nanmean(dt[valid] <= -1)                 # 気温が1℃以上下がる時刻の割合
    base_warm = np.nanmean(dt[valid] >= 1)                  # (参考: 上昇の割合。現在は未使用)
    base_rain = np.nanmean(P['rain'][~np.isnan(P['aws'])])  # 前後60分に降水がある時刻の割合
    for d in DIFFS:
        for w in WSS:
            e = events(P, d, w)
            if len(e) == 0:
                continue
            t = dt[e]; t = t[~np.isnan(t)]
            ad = P['ad'][e]
            sw = np.mean((ad >= 202.5) & (ad <= 247.5))     # 急変後が SSW〜WSW の割合
            res.append(dict(
                station=name, diff=d, ws=w, n=len(e), per_year=len(e) / P['years'],
                cool_enrich=np.mean(t <= -1) / base_cool,   # 気温低下の起きやすさ(基準の何倍か)
                abs_dT=np.mean(np.abs(t)),
                rain_enrich=np.mean(P['rain'][e]) / base_rain,
                sw_after=sw * 100,
                n_after=np.mean((ad >= 315) | (ad <= 45)) * 100,
                e_after=np.mean((ad >= 45) & (ad <= 135)) * 100))
R = pd.DataFrame(res); R.to_csv(f'{O}/threshold_grid.csv', index=False)

# --- ヒートマップ: 横軸=風速の閾値、縦軸=風向差の閾値、色と数字=各指標 ----------
fig, axs = plt.subplots(2, 4, figsize=(21, 9))
cols = [('per_year', 'Events per year (log10)'), ('abs_dT', 'Mean |dTemp| (C)'),
        ('rain_enrich', 'Rain enrichment (x climatology)'), ('sw_after', '% with after-dir SSW-WSW')]
for r, name in enumerate(['haneda', 'narita']):
    S = R[R.station == name]
    for c, (k, tit) in enumerate(cols):
        M = S.pivot(index='diff', columns='ws', values=k).reindex(index=DIFFS, columns=WSS)
        V = np.log10(M) if k == 'per_year' else M          # 件数は桁が違うので色は対数で表す
        ax = axs[r, c]; im = ax.imshow(V, cmap='viridis', aspect='auto', origin='lower')
        ax.set_xticks(range(len(WSS))); ax.set_xticklabels(WSS)
        ax.set_yticks(range(len(DIFFS))); ax.set_yticklabels(DIFFS)
        ax.set_xlabel('min wind speed after (m/s)'); ax.set_ylabel('min direction change (deg)')
        ax.set_title(f'{name}: {tit}', fontsize=10)
        for i in range(len(DIFFS)):
            for j in range(len(WSS)):
                v = M.values[i, j]                         # セルの数字は対数ではなく元の値
                if np.isfinite(v):
                    ax.text(j, i, f'{v:.0f}' if k in ('per_year', 'sw_after') else f'{v:.1f}',
                            ha='center', va='center', fontsize=7, color='w')
        fig.colorbar(im, ax=ax, shrink=.8)
fig.tight_layout(); fig.savefig(f'{FIG}/threshold_sensitivity.png', dpi=90)

# 現在の閾値(風速5 m/s、風向差90°)を通る行・列を表で表示して確認する
pd.set_option('display.width', 200)
for name in ['haneda', 'narita']:
    print(name)
    print(R[(R.station == name) & (R.ws == 5)][['diff', 'n', 'per_year', 'cool_enrich', 'abs_dT', 'rain_enrich',
                                                'sw_after', 'n_after', 'e_after']].round(2).to_string(index=False))
    print(R[(R.station == name) & (R['diff'] == 90)][['ws', 'n', 'per_year', 'cool_enrich', 'abs_dT',
                                                       'rain_enrich', 'sw_after']].round(2).to_string(index=False))
