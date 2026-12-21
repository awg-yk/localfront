"""温度傾度を「格子2つ分(今: 中心差分 ±1格子)」と「格子4つ分(±2格子)」で計算して比べる。
(1) 冬の時刻からランダムに選んだ600時刻で、全格子の G の上位5%・10%を求める(しきい値)
(2) よい5事例で、毎時の 50 km 以上の線(風の条件あり)を比べる"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/localfront/2_kanto_front/scripts')
import kanto_grid as K, make_viewer_data as MV
from multiprocessing import Pool
MV.init('/tmp/claude-0/s/873428040939/scratchpad/hourly.pkl', '/home/user/localfront/2_kanto_front/data/kanto_amedas_stations_alt200.csv', 21.6, 17.4)
A, names, xy, mask = MV.A, MV.names, MV.xy, MV.mask

def grad_m(T, m):
    dx, dy = K.DX, K.DY
    dTdx = np.full(T.shape, np.nan); dTdy = np.full(T.shape, np.nan)
    dTdx[:, m:-m] = (T[:, 2*m:] - T[:, :-2*m]) / (2*m*dx); dTdy[m:-m, :] = (T[2*m:, :] - T[:-2*m, :]) / (2*m*dy)
    G = np.hypot(dTdx, dTdy)
    nx = dTdx / np.where(G > 0, G, np.nan); ny = dTdy / np.where(G > 0, G, np.nan)
    dGdy, dGdx = np.gradient(G, dy, dx)
    return G * 100, -(dGdx * nx + dGdy * ny), nx, ny

def field(t):
    T = np.array([A[n].temp.get(t, np.nan) for n in names]); ws = np.array([A[n].ws.get(t, np.nan) for n in names])
    wd = np.array([A[n].wd.get(t, np.nan) for n in names])
    Vs = -ws*np.cos(np.radians(wd)); Us = -ws*np.sin(np.radians(wd)); Vs[ws == 0] = 0; Us[ws == 0] = 0
    return K.interp(xy, T, mask), K.interp(xy, Vs, mask), K.interp(xy, Us, mask)

def sample(t):
    F, _, _ = field(t)
    if not np.isfinite(F[mask]).any(): return None
    out = []
    for m in (1, 2):
        G = grad_m(F, m)[0]; out.append(G[mask & np.isfinite(G)])
    return out

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    hrs = pd.date_range('2009-11-01', '2025-03-31 23:00', freq='h'); hrs = hrs[hrs.month.isin([11, 12, 1, 2, 3])]
    pick = list(rng.choice(hrs, 600, replace=False))
    with Pool(4) as p: R = [r for r in p.map(sample, pick) if r is not None]
    thr = {}
    for j, m in enumerate((1, 2)):
        g = np.concatenate([r[j] for r in R]); thr[m] = (np.percentile(g, 95), np.percentile(g, 90))
        print(f'格子{2*m}つ分: 上位5% {thr[m][0]:.1f}, 上位10% {thr[m][1]:.1f} ℃/100 km')
    E = pd.read_csv('/home/user/localfront/2_kanto_front/data/cad_ohara_events.csv', parse_dates=['start', 'end'])
    for no in [1023, 1028, 1039, 1079, 1084]:
        r = E.iloc[no - 1001]; row = {1: [], 2: []}
        for t in pd.date_range(r.start, r.end, freq='h'):
            F, V, U = field(t)
            for m in (1, 2):
                G, TFP, nx, ny = grad_m(F, m) if m == 2 else K.gradients(F)
                L = [x for x in K.front_runs(G, TFP, nx, ny, V, thr[m][0], 50, U) if K.wind_ok(x)]
                row[m].append(f"{max([x['len_km'] for x in L], default=0):.0f}")
        print(no, f'{r.start:%m-%d %H}時〜 線の長さ(km、上位5%・風あり、0=なし)')
        for m in (1, 2): print(f'   格子{2*m}つ分:', ' '.join(f'{v:>3}' for v in row[m]))
