"""閾値(風向差 x 急変後風速)の感度解析。各組み合わせで事例を抽出し、
事例数と、気温・降水・風向の特徴量を比べる。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detect import angdiff
O = sys.argv[1]
import os; FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures'); os.makedirs(FIG, exist_ok=True); N = 3
DIFFS = [30,45,60,75,90,105,120]; WSS = [2,3,4,5,6,7,8]

def prep(df):
    th = np.deg2rad(df.wdir.values)
    s = pd.DataFrame({'x':np.cos(th),'y':np.sin(th),'ws':df.ws.values}, index=df.index)
    r = s.rolling(N, min_periods=N).mean()
    bd = np.rad2deg(np.arctan2(r.y.shift(1), r.x.shift(1))) % 360
    ad = np.rad2deg(np.arctan2(r.y.shift(-(N-1)), r.x.shift(-(N-1)))) % 360
    aws = r.ws.shift(-(N-1)).values
    wd = df.wdir
    dpt = np.vstack([angdiff(wd.shift(-k).values, bd.values) for k in range(N)])   # 各点の前平均風向からの差
    dpt_min = dpt.min(axis=0); dmean = angdiff(ad.values, bd.values)
    tr = df.temp.rolling(N, min_periods=N).mean()
    dtemp = (tr.shift(-(N-1)) - tr.shift(1)).values
    rain = (df.rain>0).astype(float)
    rsum = rain.rolling(12, min_periods=1).sum().shift(-5).values   # 前後約1h(i-6..i+5)
    return dict(bd=bd.values, ad=ad.values, aws=aws, dmin=np.fmin(dpt_min, dmean), dtemp=dtemp, rain=rsum>0, n=len(df),
                years=(df.index[-1]-df.index[0]).days/365.25)

def events(P, dmin, ws, gap=6):
    ok = (P['dmin']>=dmin) & (P['aws']>=ws)
    idx = np.flatnonzero(ok)
    if len(idx)==0: return idx
    first = np.r_[True, np.diff(idx)>gap]
    return idx[first]

res = []
for name in ['haneda','narita']:
    df = pd.read_pickle(f'{O}/{name}_clean.pkl'); P = prep(df)
    dt = P['dtemp']; valid = ~np.isnan(dt)
    base_cool = np.nanmean(dt[valid] <= -1); base_warm = np.nanmean(dt[valid] >= 1)
    base_rain = np.nanmean(P['rain'][~np.isnan(P['aws'])])
    for d in DIFFS:
        for w in WSS:
            e = events(P, d, w)
            if len(e)==0: continue
            t = dt[e]; t = t[~np.isnan(t)]
            ad = P['ad'][e]; sw = np.mean((ad>=202.5)&(ad<=247.5))     # SSW-WSW
            res.append(dict(station=name, diff=d, ws=w, n=len(e), per_year=len(e)/P['years'],
                cool_enrich=np.mean(t<=-1)/base_cool, abs_dT=np.mean(np.abs(t)), rain_enrich=np.mean(P['rain'][e])/base_rain,
                sw_after=sw*100, n_after=np.mean((ad>=315)|(ad<=45))*100, e_after=np.mean((ad>=45)&(ad<=135))*100))
R = pd.DataFrame(res); R.to_csv(f'{O}/threshold_grid.csv', index=False)

fig, axs = plt.subplots(2,4, figsize=(21,9))
cols = [('per_year','Events per year (log10)'),('abs_dT','Mean |dTemp| (C)'),('rain_enrich','Rain enrichment (x climatology)'),('sw_after','% with after-dir SSW-WSW')]
for r,name in enumerate(['haneda','narita']):
    S = R[R.station==name]
    for c,(k,tit) in enumerate(cols):
        M = S.pivot(index='diff', columns='ws', values=k).reindex(index=DIFFS, columns=WSS)
        V = np.log10(M) if k=='per_year' else M
        ax = axs[r,c]; im = ax.imshow(V, cmap='viridis', aspect='auto', origin='lower')
        ax.set_xticks(range(len(WSS))); ax.set_xticklabels(WSS); ax.set_yticks(range(len(DIFFS))); ax.set_yticklabels(DIFFS)
        ax.set_xlabel('min wind speed after (m/s)'); ax.set_ylabel('min direction change (deg)'); ax.set_title(f'{name}: {tit}', fontsize=10)
        for i in range(len(DIFFS)):
            for j in range(len(WSS)):
                v = M.values[i,j]
                if np.isfinite(v): ax.text(j,i,f'{v:.0f}' if k in('per_year','sw_after') else f'{v:.1f}', ha='center', va='center', fontsize=7, color='w')
        fig.colorbar(im, ax=ax, shrink=.8)
fig.tight_layout(); fig.savefig(f'{FIG}/threshold_sensitivity.png', dpi=90)
pd.set_option('display.width',200)
for name in ['haneda','narita']:
    print(name); print(R[(R.station==name)&(R.ws==5)][['diff','n','per_year','cool_enrich','abs_dT','rain_enrich','sw_after','n_after','e_after']].round(2).to_string(index=False))
    print(R[(R.station==name)&(R['diff']==90)][['ws','n','per_year','cool_enrich','abs_dT','rain_enrich','sw_after']].round(2).to_string(index=False))
