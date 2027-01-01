"""条件②に使う地点を、標高ではなく緯度・経度で区切る案の比較(2027-01-01、ユーザーの案。奥の地点だけを外し、ほかの地点に影響を出さない)。組の決め方は今と同じで、地点を除いてから隣どうしの網を作り直す。数え方は kanto_plain_station_test.py と同じ
使い方: python3 kanto_region_station_test.py <kanto_plain_station_test.py と同じ6つの引数>"""
from kanto_plain_station_test import *
LA, LO = ({n: float(St[n][k]) for n in ALL} for k in (0, 1))
LN = pickle.load(open(CP, 'rb')); ts = lambda s: pd.Timestamp(s.replace('時', ':00')); uv = lambda x: ((-x.ws * np.sin(np.radians(x.wd))).where(x.ws != 0, 0), (-x.ws * np.cos(np.radians(x.wd))).where(x.ws != 0, 0)); PP = []
for r in pd.read_csv(f'{D}/paper_cases.csv').itertuples():
    a, b = ts(r.期間.split('〜')[0]), ts(f"{r.期間[:4]}-{r.期間.split('〜')[1]}"); h = pd.date_range(a - pd.Timedelta('36h'), b + pd.Timedelta('36h'), freq='h'); Y = pd.DataFrame({f'{k}_{q}': v for k, s in (('cho', '銚子'), ('tat', '館山')) for y in [P[s].reindex(h)] for q, v in zip(('ws', 'u', 'v'), (y.ws, *(z.round(2) for z in uv(y))))}); PP.append((r.種類, a, b, h, (PR.sea_wind(Y, 'cho') | PR.sea_wind(Y, 'tat')).values.astype(bool), [n for n in ALL if P[n][['temp', 'ws']].reindex(h).notna().all(axis=1).mean() > .5]))


def row(name, keep, ks=(2, 3)):
    N = [n for n in ALL if keep(n)]; X, A, B, m, h, c = count(N, I); n = m.sum(1); mid = (X[A] + X[B]) / 2; pn = [count([x for x in g if keep(x)], t)[3].sum(1) for _, _, _, t, _, g in PP]; o = []
    for k in ks:
        on, E = detect(n, k); far = []; cho = []
        for a, b in zip(E.start, E.end):
            u = v = 0; w = []
            for i in range(ix[a], ix[b] + 1):
                if not on[i]: continue
                w.append({N[x] for x in h[i][m[i]]} == {'銚子'})
                if LN[i]: d = cKDTree(max(LN[i], key=lambda l: l['w'])['q']).query(mid[m[i]])[0] > 20; u += d.sum(); v += len(d)
            far.append(u / v if v else 1); cho.append(np.mean(w))
        pa = [(t != '局地前線なし', ov(events(s & (y >= k), hh, 6), a, b)) for (t, a, b, hh, s, _), y in zip(PP, pn)]; s = lambda i: ov(E, *J1[J1.event == i][['start', 'end']].values[0])
        o.append(dict(案=name, 地点=len(N), 組=k, 事例=len(E), No1=s(1), No2=s(2), No3_10=hit(E, J1[J1.event.between(3, 10)]), 今190=hit(E, J1), 今の確認41=hit(E, J1[J1.label.notna()]), 確認57=hit(E, C), 熱110=hit(E, fr(0)), 房総77=hit(E, fr(1)), CAD30=hit(E, fr(2)), 東風66=hit(E, fr(3)), 論文15=sum(y for x, y in pa if x), 前線なし=sum(y for x, y in pa if not x), 離れた=int((np.array(far) >= .5).sum()), 銚子だけ=int((np.array(cho) >= .5).sum())))
    return o


if __name__ == '__main__':
    print(' '.join(f'{n.split("（")[0]}({LA[n]:.2f},{LO[n]:.2f},{ALT[n]:.0f}m)' for n in sorted(ALL, key=lambda n: -LA[n]))); o = row('標高80未満', lambda n: ALT[n] < 80)
    for z in (36.6, 36.5, 36.4, 36.3, 36.2, 36.1, 36.0, 35.9): o += row(f'北緯{z}より南', lambda n: LA[n] < z)
    for z, w in ((36.5, 139.35), (36.4, 139.35), (36.3, 139.35), (36.2, 139.35), (36.0, 139.35)): o += row(f'北緯{z}より南、かつ(東経{w}より東 か 北緯35.5より南)', lambda n: LA[n] < z and (LO[n] > w or LA[n] < 35.5), (2,))
    pd.options.display.width = 260; pd.options.display.max_columns = 30; print(pd.DataFrame(o).to_string())
