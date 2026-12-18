"""ウィンドプロファイラ(上空の風)と地上の風から、1時間ごとに「前線の縦の構造があるか」を判定する。
この判定条件は、地上の格子法の結果と照らし合わせる前に決めて固定した(2026-12-15)。

【判定に使う風】
  - 上空: 熊谷・水戸・勝浦のウィンドプロファイラ。HH:00(日本時)の判定には、HH-0:20、HH-0:10、HH:00 の3つの10分値を
    高さごとに平均した南北成分 v(南風が正)を使う。品質の記号が 128 の値だけを使う(全体の約99%)。
  - 地上: 同じ地点のアメダス(熊谷・水戸・勝浦)の時別値の南風成分 Vs = -風速×cos(風向)(静穏は0)。
  - しきい値の ±1 m/s は、地上の前線の定義(暖かい側が南風 +1、冷たい側が北風 -1)と同じ値にそろえた。

【判定A(地上の風を一番下の段に入れる。既定)】
  冷たい側の構造 C(熊谷・水戸それぞれ):
      地上の Vs <= -1(北寄り) かつ 高さ1500 m以下のどこかで v >= +1(南寄り)
      = 地上付近の北寄りの冷たい空気の上に、南寄りの風が乗っている。
      判定できない: 高さ1500 m以下の有効な高さが2つ未満、または地上の風が欠測。
  暖かい側の構造 W(勝浦):
      地上の Vs >= +1 かつ 高さ1000 m以下の v の平均 >= +1(下層から南寄り)。
      判定できない: 高さ1000 m以下の有効な高さが1つもない、または地上の風が欠測。
  前線の構造 PF = W かつ (C熊谷 または C水戸)
      判定できる時刻 = 勝浦が判定でき、熊谷・水戸の少なくとも一方が判定できる時刻。

【判定B(上空の風だけ。地上の風を使わない)】
  地上の格子法は、地上の風(この3地点も含む)を使っているので、判定Aは完全には独立でない。そのため、上空の風だけの版も作る。
  C': 有効な一番低い高さの v <= -1 かつ それより上で1500 m以下のどこかで v >= +1
  W': 高さ1000 m以下の v の平均 >= +1
  PF' = W' かつ (C'熊谷 または C'水戸)。最も低い高さは約300 mなので、それより薄い冷たい空気の層は判定Bでは見えない。

使い方: python3 windprofiler_criterion.py <hourly.pkl> <出力csv> <wp_YYYY.csv.gz> [...]
高さの段: 2013年までは 394, 690, 985, 1281 m …、2014年からは 291, 582, 873 m …。判定は「1500 m以下」「1000 m以下」で数えるので、
  どちらの段でもそのまま使える(1000 m以下の段は、2013年まで3つ、2014年から3つ)。
出力: 11〜3月の毎時の判定(True/False、判定できない時刻は空欄)と、判定に使った値。
"""
import sys, pickle
import numpy as np, pandas as pd

AMEDAS = {'kumagaya': '熊谷', 'mito': '水戸', 'katsuura': '勝浦'}
H_COLD, H_WARM, V1 = 1500, 1000, 1.0
MONTHS = [11, 12, 1, 2, 3]   # 2026-12-18 に 12〜2月から11〜3月へ広げた(地上の解析と同じ)


def hourly_profile(files):
    """10分値 → 毎時(HH-0:20〜HH:00 の平均)。戻り値: index=(time, station, height_m)、列 v。"""
    out = []
    for f in files:
        w = pd.read_csv(f, parse_dates=['time'], usecols=['time', 'station', 'height_m', 'v', 'qc'])
        w = w[(w.qc == 128) & w.v.notna() & (w.height_m <= H_COLD)]
        w['hour'] = w.time.dt.ceil('h')
        w = w[(w.hour - w.time) <= pd.Timedelta('20min')]
        w = w[w.hour.dt.month.isin(MONTHS)]
        out.append(w.groupby(['hour', 'station', 'height_m']).v.mean())
    s = pd.concat(out)
    return s[~s.index.duplicated()]


def judge(P, A):
    hours = P.index.get_level_values(0).unique().sort_values()
    rows = []
    for st in AMEDAS:
        a = A[AMEDAS[st]]; Vs = -a.ws * np.cos(np.radians(a.wd)); Vs[a.ws == 0] = 0.0
        p = P.xs(st, level='station')
        g = p.groupby(level='hour')
        n1500 = g.size()
        low = p.groupby(level='hour').apply(lambda x: x.iloc[0])                    # 有効な一番低い高さの v
        vmax = g.max()
        # 一番低い高さより上での最大(判定B用)
        vmax_above = p.groupby(level='hour').apply(lambda x: x.iloc[1:].max() if len(x) > 1 else np.nan)
        pw = p[p.index.get_level_values('height_m') <= H_WARM].groupby(level='hour')
        vmean1000 = pw.mean(); n1000 = pw.size()
        d = pd.DataFrame({'n1500': n1500, 'v_low': low, 'vmax1500': vmax, 'vmax_above': vmax_above,
                          'vmean1000': vmean1000, 'n1000': n1000}).reindex(hours)
        d['Vs_sfc'] = Vs.reindex(hours).values
        d.columns = [f'{st}_{c}' for c in d.columns]
        rows.append(d)
    D = pd.concat(rows, axis=1)

    def tri(cond, ok):          # True/False、判定できないときは NaN
        return pd.Series(np.where(ok, cond, np.nan), index=D.index)

    for st in ('kumagaya', 'mito'):
        n = D[f'{st}_n1500'].fillna(0); sfc = D[f'{st}_Vs_sfc']
        D[f'C_{st}'] = tri((sfc <= -V1) & (D[f'{st}_vmax1500'] >= V1), (n >= 2) & sfc.notna())
        D[f'Cb_{st}'] = tri((D[f'{st}_v_low'] <= -V1) & (D[f'{st}_vmax_above'] >= V1), n >= 2)
    k = 'katsuura'; sfc = D[f'{k}_Vs_sfc']; n = D[f'{k}_n1000'].fillna(0)
    D['W'] = tri((sfc >= V1) & (D[f'{k}_vmean1000'] >= V1), (n >= 1) & sfc.notna())
    D['Wb'] = tri(D[f'{k}_vmean1000'] >= V1, n >= 1)
    for c, w, pf in (('C', 'W', 'PF'), ('Cb', 'Wb', 'PFb')):
        ck, cm = D[f'{c}_kumagaya'], D[f'{c}_mito']
        anyC = (ck == 1) | (cm == 1); okC = ck.notna() | cm.notna()
        D[pf] = tri((D[w] == 1) & anyC, D[w].notna() & okC)
    return D


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); out = sys.argv[2]
    P = hourly_profile(sys.argv[3:])
    D = judge(P, A)
    D.index.name = 'time'; D.round(2).to_csv(out)
    for c in ('C_kumagaya', 'C_mito', 'W', 'PF', 'Cb_kumagaya', 'Cb_mito', 'Wb', 'PFb'):
        s = D[c]; print(f'{c:12s} 判定できる時刻 {s.notna().mean()*100:5.1f}%  うち該当 {s.mean()*100:5.1f}%')
