"""局地前線が羽田・成田を通った時刻を10分値で求め、1時間ごとの前線の位置から、その時刻をどれだけ見積もれるかを調べる(2023/24冬)。

【事例】 格子法の基本の条件(上位5%・50 km以上・風の差2 m/s以上・3時間以上)の事例のうち、2023/24冬(11〜3月)の25事例。
        各事例の3時間前から3時間後まで、1時間ごとに前線の位置を求める。
【前線の位置】 kanto_speed.py と同じ(条件を満たす前線ラインを、kanto_extend.py の方法で延ばした線。2 kmおきの点)。
        しきい値だけ基本の条件(上位5%、21.6 ℃/100 km)にする。
【地点と前線の距離 s】 地点から一番近い前線の点までの、前線に直角な向きの距離(km)。暖かい側が正、冷たい側が負。
        地点が前線の端より先にある(直角でない)ときは使わない(直角の向きとのずれ = 前線に沿った向きの距離が10 km以上)。
        |s| が60 km を超えるときも使わない(前線が遠い)。
【前線の通過(時別値)】 となり合う2つの正時で s の符号が変わったとき、その1時間の間に前線が地点を通ったとする。
        時別値での通過時刻 = s が0になる時刻(2つの正時の s を直線でつなぐ)。
        冷たい側 → 暖かい側(s が − から +)= 暖かい空気が来た(暖域の通過)。逆 = 冷たい空気が来た。
【前線の通過(10分値、「実際」の時刻)】 その1時間の前後30分を含む2時間の中で、30分間の気温の変化が最も大きい時刻
        (暖かい空気が来たときは上昇、冷たい空気が来たときは下降)。時刻は、その30分間の真ん中とする。
        向きの合った30分間の変化が1.0 ℃以上(暖かい空気は+1.0 ℃以上、冷たい空気は−1.0 ℃以下)のものを「はっきりした通過」とする。
【見積もり】 通過の k 時間前(k = 1, 2, 3)の正時 h0 に立ち、h0 での距離 s と、直前1時間(または3時間)の s の変化(速さ)から、
        s が0になる時刻を見積もる。速さが前線を近づける向きでないときは「来ない」と見積もったことにする。
        誤差 = 見積もった時刻 − 10分値の通過時刻(分)。
【空港の周りの速度】 空港から40 km以内の地点の10分値の通過時刻(同じ事例・同じ向き・空港の通過の前後3時間以内)に平面を当てはめ、
        通過時刻の傾きから前線の速さ(km/h)を出す(3地点以上)。時別値の速さ(空港での s の1時間の変化)と比べる。
【空港の風の変化】 はっきりした通過の前後(通過の45〜15分前と15〜45分後)の平均の風(ベクトル平均)を比べ、
        風向の差と通過後の風速が、航空気象の風向急変の基本条件(風向差90°以上、急変後5 m/s以上)に当たるかを見る。
出力: <data>/airport_passages.csv(全60地点の通過)、airport_arrival.csv(空港の見積もり)、airport_arrival_summary.md、
      <figures>/airport_arrival.png
使い方: python3 kanto_airport_arrival.py <hourly.pkl> <tenmin.pkl> <stations.csv> <data> <figures>
"""
import sys, pickle, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kanto_grid as K
import kanto_speed as KS
from kanto_common import load_stations

SMAX, ALONG, PAD, DT_CLEAR, R_LOCAL = 60.0, 10.0, 3, 1.0, 40.0
AIRPORTS = ['羽田', '成田']


def dist_signed(st, X):
    """前線の位置 st(hour_state の結果)と地点 X(km)から、前線に直角な距離 s(暖かい側が正)。使えないときは NaN。"""
    if st is None: return np.nan
    ok = np.isfinite(st['n']).all(1)
    if not ok.any(): return np.nan
    P, n = st['P'][ok], st['n'][ok]
    d = np.hypot(*(P - X).T); j = int(np.argmin(d))
    s = float(((X - P[j]) * n[j]).sum()); along = math.sqrt(max(d[j] ** 2 - s ** 2, 0))
    return s if (along < ALONG and abs(s) <= SMAX) else np.nan


def passage_10min(T10, h, warm):
    """時刻 h〜h+1時間の通過を、10分値の気温で求める。返り値: (通過時刻, 30分の気温変化)"""
    w = T10.loc[h - pd.Timedelta('30min'): h + pd.Timedelta('90min')]
    d = (w.shift(-3) - w).dropna()                 # 30分後との差(10分おき3つ先)
    if d.empty: return pd.NaT, np.nan
    d = d if warm else -d
    t = d.idxmax(); return t + pd.Timedelta('15min'), float(d.max()) * (1 if warm else -1)


if __name__ == '__main__':
    A = pickle.load(open(sys.argv[1], 'rb')); T10 = pickle.load(open(sys.argv[2], 'rb'))
    S = load_stations(sys.argv[3]); D, Fg = sys.argv[4], sys.argv[5]
    T10['つくば（館野）'] = T10.pop('つくば')
    names = [n for n in S if n in A]; xy = K.station_xy(S, names); mask = K.make_mask(xy)
    R = np.load(f'{D}/nm_runs.npz')
    KS.A, KS.names, KS.xy, KS.mask, KS.THR = A, names, xy, mask, float(R['thrs'][1])
    XY = dict(zip(names, xy))
    E = pd.read_csv(f'{D}/nm_events_base.csv', parse_dates=['start']); E['end'] = pd.to_datetime(E.end, format='%Y-%m-%d %H')
    E = E[(E.start >= '2023-11-01') & (E.start < '2024-04-01')].reset_index(drop=True)
    print('事例', len(E), ' しきい値', KS.THR, flush=True)

    P, Sd = [], {}
    for e, r in E.iterrows():
        hrs = pd.date_range(r.start - pd.Timedelta(hours=PAD), r.end + pd.Timedelta(hours=PAD), freq='h')
        st = {t: KS.hour_state(t) for t in hrs}
        s = pd.DataFrame({n: [dist_signed(st[t], XY[n]) for t in hrs] for n in names}, index=hrs)
        Sd[e] = s
        for n in names:
            if n not in T10: continue
            v = s[n].values
            for i in range(len(hrs) - 1):
                if not (np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] < 0): continue
                warm = v[i] < 0 < v[i + 1]
                th = hrs[i] + pd.Timedelta(hours=v[i] / (v[i] - v[i + 1]))
                t10, dT = passage_10min(T10[n].temp, hrs[i], warm)
                P.append(dict(event=e, station=n, h=hrs[i], warm=warm, s0=v[i], s1=v[i + 1], t_hourly=th, t_10min=t10, dT30=dT,
                              in_event=bool(r.start <= hrs[i] <= r.end)))
        print(f'{e + 1}/{len(E)}', flush=True)
    P = pd.DataFrame(P); P['clear'] = np.where(P.warm, P.dT30 >= DT_CLEAR, P.dT30 <= -DT_CLEAR)
    P['err_hourly_min'] = (P.t_hourly - P.t_10min).dt.total_seconds() / 60
    P.to_csv(f'{D}/airport_passages.csv', index=False)

    # 見積もり(全地点の通過)と、空港の周りの速度
    rows = []
    for _, p in P.iterrows():
        s = Sd[p.event][p.station]
        row = dict(event=p.event, station=p.station, warm=p.warm, t_10min=p.t_10min, dT30=p.dT30, clear=p.clear,
                   err_hourly_min=p.err_hourly_min, v_hourly=abs(p.s1 - p.s0))
        for k in (1, 2, 3):
            h0 = p.h - pd.Timedelta(hours=k - 1)
            for m in (1, 3):
                a_, b_ = s.get(h0, np.nan), s.get(h0 - pd.Timedelta(hours=m), np.nan)
                key = f'err_k{k}_v{m}'
                if not (np.isfinite(a_) and np.isfinite(b_)): row[key] = np.nan; continue
                v = (a_ - b_) / m
                if v == 0 or np.sign(-a_) != np.sign(v): row[key] = np.inf; continue     # 来ないと見積もった
                row[key] = (h0 + pd.Timedelta(hours=-a_ / v) - p.t_10min).total_seconds() / 60
        if p.station in AIRPORTS:
            X0 = XY[p.station]
            q = P[(P.event == p.event) & (P.warm == p.warm) & P.t_10min.notna()].copy()
            q['d'] = [np.hypot(*(XY[n] - X0)) for n in q.station]
            q = q[(q.d <= R_LOCAL) & ((q.t_10min - p.t_10min).abs() <= pd.Timedelta(hours=3))]
            q = q.sort_values('d').drop_duplicates('station')
            row['n_local'] = len(q)
            if len(q) >= 3:
                X = np.array([XY[n] for n in q.station]); tt = (q.t_10min - p.t_10min).dt.total_seconds().values / 3600
                M = np.c_[np.ones(len(q)), X - X0]; coef, *_ = np.linalg.lstsq(M, tt, rcond=None)
                g = np.hypot(coef[1], coef[2]); row['v_local'] = 1 / g if g > 0 else np.nan
                row['rms_local_min'] = float(np.sqrt(np.mean((M @ coef - tt) ** 2)) * 60)
        if p.station in AIRPORTS and pd.notna(p.t_10min):
            def vec(a, b):
                x = T10[p.station].loc[a:b]; w = x.ws.fillna(0); r_ = np.radians(x.wd.fillna(0))
                return float((-w * np.sin(r_)).mean()), float((-w * np.cos(r_)).mean())
            t = p.t_10min; m15, m45 = pd.Timedelta('15min'), pd.Timedelta('45min')
            ub, vb = vec(t - m45, t - m15); ua, va = vec(t + m15, t + m45)
            db, da = np.degrees(np.arctan2(-ub, -vb)) % 360, np.degrees(np.arctan2(-ua, -va)) % 360
            row.update(wd_before=db, ws_before=np.hypot(ub, vb), wd_after=da, ws_after=np.hypot(ua, va),
                       wd_diff=abs((da - db + 180) % 360 - 180), dV_south=va - vb)
        rows.append(row)
    R2 = pd.DataFrame(rows); R2.to_csv(f'{D}/airport_arrival.csv', index=False)
    Ra = R2[R2.station.isin(AIRPORTS)]

    # まとめ
    L = ['# 空港への局地前線の到着時刻(2023/24冬、10分値)', '',
         f'事例: 基本の条件の{len(E)}事例(事例の3時間前〜3時間後を含む)。',
         f'前線の通過(全地点): {len(P)} 回、うち10分値で30分の気温変化 ≥ {DT_CLEAR} ℃ のはっきりした通過 {int(P.clear.sum())} 回。', '']
    c = P[P.clear]
    L += ['## 時別値の通過時刻と10分値の通過時刻の差(全地点、はっきりした通過)', '',
          f'- 差(時別値 − 10分値)の中央値 {c.err_hourly_min.median():+.0f} 分、絶対値の中央値 {c.err_hourly_min.abs().median():.0f} 分、'
          f'絶対値の75% {c.err_hourly_min.abs().quantile(.75):.0f} 分、30分以内 {(c.err_hourly_min.abs() <= 30).mean() * 100:.0f}%、60分以内 {(c.err_hourly_min.abs() <= 60).mean() * 100:.0f}%', '']
    L += ['## 1時間ごとの前線の位置と速さからの見積もり(全地点、はっきりした通過)', '',
          '| 何時間前の正時から | 速さ | 件数 | 「来ない」と見積もった | ±30分以内 | ±60分以内 | 誤差の絶対値の中央値 |', '|---|---|---|---|---|---|---|']
    cc = R2[R2.clear]
    for k in (1, 2, 3):
        for m in (1, 3):
            e_ = cc[f'err_k{k}_v{m}'].dropna(); fin = e_[np.isfinite(e_)]
            if not len(e_): continue
            L.append(f'| {k} 時間前 | 直前{m}時間 | {len(e_)} | {np.isinf(e_).mean() * 100:.0f}% | {(fin.abs() <= 30).sum() / len(e_) * 100:.0f}% | '
                     f'{(fin.abs() <= 60).sum() / len(e_) * 100:.0f}% | {fin.abs().median():.0f} 分 |')
    L += ['', '(「k 時間前」は、通過をはさむ1時間の始まりの正時を1時間前とする。そのため、実際の通過までの時間は k−1 〜 k 時間。)', '']
    L += ['## 空港', '']
    for ap in AIRPORTS:
        x = Ra[Ra.station == ap]
        L += [f'### {ap}: 通過 {len(x)} 回(はっきりした通過 {int(x.clear.sum())} 回、暖かい空気が来た {int(x.warm.sum())} 回)', '']
        if len(x):
            L += ['| 時刻(10分値) | 向き | 30分の気温変化 | 時別値の時刻の差 | 1時間前の見積もりの差(1時間の速さ) | 2時間前 | 3時間前 | 時別値の速さ | 周りの10分値の速さ(地点数) |',
                  '|---|---|---|---|---|---|---|---|---|']
            f = lambda v: '—' if pd.isna(v) else ('来ない' if np.isinf(v) else f'{v:+.0f} 分')
            for _, r in x.sort_values('t_10min').iterrows():
                L.append(f'| {r.t_10min:%m/%d %H:%M} | {"暖" if r.warm else "寒"} | {r.dT30:+.1f} ℃ | {f(r.err_hourly_min)} | {f(r.err_k1_v1)} | {f(r.err_k2_v1)} | {f(r.err_k3_v1)} | '
                         f'{r.v_hourly:.1f} km/h | {"—" if pd.isna(r.get("v_local")) else f"{r.v_local:.1f} km/h"} ({int(r.n_local)}) |')
            L.append('')
    c2 = Ra[Ra.clear]
    L += ['## 空港での風の変化(はっきりした通過、羽田と成田)', '',
          f'- {len(c2)} 回のうち、風向差90°以上 {(c2.wd_diff >= 90).sum()} 回、通過後の風速5 m/s以上 {(c2.ws_after >= 5).sum()} 回、'
          f'両方(航空気象の風向急変の基本条件に当たる) {((c2.wd_diff >= 90) & (c2.ws_after >= 5)).sum()} 回。',
          f'- 風向差の中央値 {c2.wd_diff.median():.0f}°、通過後の風速の中央値 {c2.ws_after.median():.1f} m/s。'
          f'暖かい空気が来たときの南風成分の変化の中央値 {c2[c2.warm].dV_south.median():+.1f} m/s、冷たい空気が来たとき {c2[~c2.warm].dV_south.median():+.1f} m/s。', '']

    # 図
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    e_ = c.err_hourly_min.clip(-120, 120)
    ax[0].hist(e_, bins=np.arange(-120, 121, 10), color='#257de0', edgecolor='white', linewidth=1)
    ax[0].axvline(0, color='#191919', lw=1)
    ax[0].set_xlabel('hourly passage time - 10-min passage time (min)'); ax[0].set_ylabel('passages (all stations)')
    ax[0].set_title(f'(a) Passage time from hourly fronts\nn={len(c)}, |diff| median {c.err_hourly_min.abs().median():.0f} min', fontsize=10)
    cats = ['within 30 min', '30-60 min', 'over 60 min', 'predicted no arrival']; cols = ['#257de0', '#8fbdf0', '#c9cdd3', '#f47230']
    bottom = np.zeros(3)
    for ci, (lab, col) in enumerate(zip(cats, cols)):
        vals = []
        for k in (1, 2, 3):
            e2 = cc[f'err_k{k}_v1'].dropna(); f2 = e2[np.isfinite(e2)].abs()
            vals.append([(f2 <= 30).sum(), ((f2 > 30) & (f2 <= 60)).sum(), (f2 > 60).sum(), np.isinf(e2).sum()][ci] / len(e2) * 100)
        ax[1].bar([1, 2, 3], vals, bottom=bottom, color=col, label=lab, width=0.6, edgecolor='white', linewidth=2); bottom += vals
    ax[1].set_xticks([1, 2, 3], ['0-1 h before', '1-2 h before', '2-3 h before']); ax[1].set_ylabel('% of passages')
    ax[1].set_title('(b) Arrival time predicted from hourly\nposition and last-hour speed (all stations)', fontsize=10)
    ax[1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False); ax[1].set_ylim(0, 100)
    for w_, col, lab in ((True, '#f47230', 'warm air arrives'), (False, '#257de0', 'cold air arrives')):
        x = c2[c2.warm == w_]
        ax[2].scatter(x.wd_diff, x.ws_after, s=60, color=col, edgecolor='white', linewidth=1.5, label=lab, zorder=3)
    ax[2].axvline(90, color='#666666', lw=1, ls='--'); ax[2].axhline(5, color='#666666', lw=1, ls='--')
    ax[2].text(178, 5.2, 'aviation wind-shift criteria\n(>=90 deg, >=5 m/s)', fontsize=8, color='#666666', va='bottom', ha='right')
    ax[2].set_xlim(0, 180); ax[2].set_ylim(0, 12); ax[2].set_xlabel('wind direction change (deg)'); ax[2].set_ylabel('wind speed after passage (m/s)')
    ax[2].set_title(f'(c) Wind change at Haneda/Narita\nduring local-front passages (n={len(c2)})', fontsize=10); ax[2].legend(fontsize=8, loc='upper left', frameon=False)
    for a_ in ax: a_.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{Fg}/3_speed/airport_arrival.png', dpi=110)
    open(f'{D}/airport_arrival_summary.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
