"""熊谷の上空1 km 以下の風から、総観規模の寒冷前線が入った時刻の目安を求める(2026-12-26、ユーザーの見方: 通過の前は地上を除いて暖気移流、通過の後は下層が寒気移流に変わる)。
使う層 = 約700 m → 約1000 m(profile_hourly の600・900)。約400 m は浅い寒気の中のことが多く、寒気と暖気の境目で風が大きく回って移流に見えるので使わない。
移流 [K/h] = 温度風の関係から、f T / g × (v ∂u/∂z − u ∂v/∂z)。上へ時計回りなら正(暖気移流)、反時計回りなら負(寒気移流)。
時刻 t = (a) t から3時間の平均が寒気移流(COLD 以下) (b) その3時間の約1000 m の平均の風が西〜北(225〜20°) (c) t の前の3時間の平均が、暖気移流か、南寄りの風(南風成分 > 0)か、(b) でない弱い風、を満たす最初の時刻。3時間のうち2時間以上の値が必要
出力: <data>/front_passage_kum.csv(event, front_kum = 事例の中で最初の時刻、before = その前の時間数、after = その後の時間数)
使い方: python3 kanto_front_passage_kum.py <data>"""
import sys
import numpy as np, pandas as pd
COLD = -.05; K = 8.55e-5 * 280 / 9.8 / 295 * 3600


def series(D):
    P = pd.read_csv(f'{D}/profile_hourly.csv.gz', index_col=0, parse_dates=True); P = P.reindex(pd.date_range(P.index[0], P.index[-1], freq='h')); u1, v1, u2, v2 = (P[f'kum_{c}{z}'] for z in (600, 900) for c in 'uv')
    A = K * ((v1 + v2) / 2 * (u2 - u1) - (u1 + u2) / 2 * (v2 - v1)); r = lambda x: x.rolling(3, min_periods=2).mean(); a, u, v = r(A), r(u2), r(v2); d = np.degrees(np.arctan2(-u, -v)) % 360; nw = (d >= 225) | (d <= 20)
    Z = pd.DataFrame(dict(A=A, a1=a.shift(-2), nw1=nw.shift(-2), a0=a.shift(1), v0=v.shift(1), nw0=nw.shift(1))); Z['hit'] = (Z.a1 <= COLD) & (Z.nw1 == True) & ((Z.a0 > 0) | (Z.v0 > 0) | (Z.nw0 == False)) & Z.a0.notna(); return Z


if __name__ == '__main__':
    D = sys.argv[1]; Z = series(D); E = pd.read_csv(f'{D}/event_exclusions.csv', parse_dates=['start', 'end']); o = []
    for e in E[E.event <= 300].itertuples():
        q = Z.loc[e.start:e.end]; h = q.index[q.hit]; t = h[0] if len(h) else pd.NaT; H = pd.Timedelta('1h'); o.append((e.event, e.start, e.end, e.hours, t, (t - e.start) / H if len(h) else np.nan, (e.end - t) / H + 1 if len(h) else np.nan, round(q.a1.notna().mean(), 2)))
    F = pd.DataFrame(o, columns=['event', 'start', 'end', 'hours', 'front_kum', 'before', 'after', 'valid']); F.to_csv(f'{D}/front_passage_kum.csv', index=False)
    print(F[F.event <= 30].to_string()); print('300事例のうち途中で入る', F.front_kum.notna().sum(), ' 前が6時間未満', (F.before < 6).sum(), ' 後ろが3時間以上', (F.after >= 3).sum(), ' 上空の値が半分未満', (F.valid < .5).sum()); print(F[F.event.isin([77, 183])].to_string())
