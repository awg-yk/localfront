"""季節別の風配図(急変前・後)。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
LAB = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
SEAS = {'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
th = np.deg2rad(np.arange(16)*22.5)
for name in ['haneda','narita']:
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    b = np.round(ev.before_dir/22.5).astype(int)%16; a = np.round(ev.after_dir/22.5).astype(int)%16
    P = {}
    for s,ms in SEAS.items():
        k = ev.t.dt.month.isin(ms).values; n = max(k.sum(),1)
        P[s] = (np.bincount(b[k],minlength=16)/n*100, np.bincount(a[k],minlength=16)/n*100, k.sum())
    rmax = max(max(v[0].max(), v[1].max()) for v in P.values())*1.05
    fig, axs = plt.subplots(2,4, figsize=(16,8.5), subplot_kw=dict(projection='polar'))
    for c,s in enumerate(SEAS):
        for r,(color,tag) in enumerate([('#4477aa','before'),('#cc6633','after')]):
            ax = axs[r,c]; ax.bar(th, P[s][r], width=np.deg2rad(20), color=color, alpha=.85)
            ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_ylim(0,rmax)
            ax.set_xticks(th[::2]); ax.set_xticklabels(LAB[::2], fontsize=8); ax.tick_params(axis='y', labelsize=7)
            ax.set_title(f'{s} {tag} (n={P[s][2]})', fontsize=11)
    fig.suptitle(f'{name}: wind direction before / after shift by season (% of events, from-direction)')
    fig.tight_layout(h_pad=3.5); fig.savefig(f"{O}/windrose_season_{name}.png", dpi=100); plt.close(fig)
