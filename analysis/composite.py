"""急変時刻を基準にした合成解析(前後6時間)。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
import os; FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures'); os.makedirs(FIG, exist_ok=True); W = 36   # ±6h (10分値で36点)
SEAS = {12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}
def quad(d):   # 風向を8方位程度でなく4象限(北/東/南/西)に
    return ['N','E','S','W'][int(((d+45)%360)//90)]

def build(name):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl')
    ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    th = np.deg2rad(df.wdir)
    df['u'] = -df.ws*np.sin(th); df['v'] = -df.ws*np.cos(th)   # 風が吹いてくる向きの成分(東西/南北)
    idx = df.index.get_indexer(ev.t)
    rel = np.arange(-W, W+1)
    out = {}
    for c in ['temp','ws','u','v','rain']:
        a = df[c].values
        M = np.full((len(ev), len(rel)), np.nan)
        for r,i in enumerate(idx):
            if i-W >= 0 and i+W < len(a): M[r] = a[i-W:i+W+1]
        out[c] = M
    base = np.nanmean(out['temp'][:, W-3:W], axis=1)       # 急変前30分の平均気温
    out['dT'] = out['temp'] - base[:,None]
    ev['season'] = ev.t.dt.month.map(SEAS)
    ev['daynight'] = np.where(ev.t.dt.hour.between(8,19),'day','night')
    ev['pair'] = [quad(b)+'→'+quad(a) for b,a in zip(ev.before_dir, ev.after_dir)]
    ev['dTsign'] = np.where(ev.dtemp<=-1,'cooling',np.where(ev.dtemp>=1,'warming','steady'))
    return df, ev, out, rel*10/60

def panel(axs, rel, out, mask, label, color):
    for ax,(c,tit) in zip(axs, [('dT','Temp change from pre-shift (C)'),('ws','Wind speed (m/s)'),('rain','Rain freq (>0 mm)')]):
        M = out[c][mask]
        if c=='rain': y = np.nanmean(M>0, axis=0)*100; ax.plot(rel, y, color=color, label=f'{label} (n={mask.sum()})')
        else:
            y = np.nanmedian(M, axis=0); ax.plot(rel, y, color=color, label=f'{label} (n={mask.sum()})')
            ax.fill_between(rel, np.nanpercentile(M,25,axis=0), np.nanpercentile(M,75,axis=0), color=color, alpha=.12)
        ax.axvline(0, color='k', lw=.6); ax.set_title(tit); ax.set_xlabel('hours from shift')

lines = []
for name in ['haneda','narita']:
    df, ev, out, rel = build(name)
    ev.to_csv(f'{O}/{name}_events_ext.csv', index=False)
    groups = {'season': ['DJF','MAM','JJA','SON'], 'daynight': ['day','night'], 'dTsign': ['cooling','steady','warming']}
    top = ev.pair.value_counts().head(4).index.tolist(); groups['pair'] = top
    fig, ax = plt.subplots(5, 3, figsize=(15, 20))
    panel(ax[0], rel, out, np.ones(len(ev),bool), 'all', 'k')
    for r,(g,vals) in enumerate(groups.items(), start=1):
        for v,col in zip(vals, plt.cm.tab10.colors):
            panel(ax[r], rel, out, (ev[g]==v).values, v, col)
        ax[r,0].set_ylabel(g)
    for a in ax[:,0]: a.legend(fontsize=7)
    for a in ax[:,2]: a.set_ylim(bottom=0)
    # 風向成分の合成(全事例)
    fig.suptitle(f'{name}: composites around wind shift (median, IQR)'); fig.tight_layout()
    fig.savefig(f'{FIG}/composite_{name}.png', dpi=90); plt.close(fig)
    # 数値要約
    base_rain = (df.rain>0).mean()*100
    L = [f'## {name} (n={len(ev)})', f'降水(>0mm)10分値の気候学的頻度: {base_rain:.1f}%']
    for tag,sl in [('前3h',slice(0,W-3)),('前1h',slice(W-6,W)),('後1h',slice(W,W+6)),('後3h',slice(W,W+18))]:
        L.append(f'  降水頻度 {tag}: {np.nanmean(out["rain"][:,sl]>0)*100:.1f}%')
    for tag,i in [('+1h',W+6),('+2h',W+12),('+3h',W+18)]:
        d = out['dT'][:,i]; L.append(f'  気温変化(対前30分平均) {tag}: 中央値 {np.nanmedian(d):.2f}, 平均 {np.nanmean(d):.2f}')
    L.append('  風速: 急変前30分平均 %.1f → 急変後30分平均 %.1f m/s' % (ev.before_ws.mean(), ev.after_ws.mean()))
    for g in ['season','daynight','pair','dTsign']:
        L.append(f'  [{g}] ' + ', '.join(f'{k}:{n}' for k,n in ev[g].value_counts().items()))
    t = ev.groupby('season').dtemp.agg(['median','mean']).round(2); L.append('  季節別 気温変化(後-前) 中央値/平均:\n'+t.to_string())
    t = ev.groupby('daynight').dtemp.agg(['median','mean']).round(2); L.append('  昼夜別:\n'+t.to_string())
    t = ev.groupby('pair').dtemp.agg(['count','median']).round(2).sort_values('count',ascending=False).head(8); L.append('  風向遷移別(前→後, 象限):\n'+t.to_string())
    ev['rain_any'] = ev.rain_any.astype(bool)
    t = ev.groupby('season').rain_any.mean().mul(100).round(0); L.append('  季節別 前後1h降水あり(%): '+t.to_dict().__str__())
    lines += L+['']
open(f'{O}/composite_summary.md','w').write('\n'.join(lines)); print('\n'.join(lines))
