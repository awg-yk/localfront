"""急変の月別・時別頻度(観測期間で正規化)と、月×時のヒートマップ。時刻はJST。"""
import sys, numpy as np, pandas as pd, calendar
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
SEAS3 = {'NDJF':[11,12,1,2],'MASO':[3,4,9,10],'MJJA':[5,6,7,8]}
COL = {'NDJF':'#3366aa','MASO':'#dd8833','MJJA':'#cc3344'}
fig, axs = plt.subplots(2,4, figsize=(22,9), gridspec_kw=dict(width_ratios=[1,1,1,1.1]))
rows=[]
for r,name in enumerate(['haneda','narita']):
    df = pd.read_pickle(f'{O}/{name}_clean.pkl'); ev = pd.read_csv(f'{O}/{name}_events.csv', parse_dates=['t'])
    days = pd.Series(1, index=df.index.normalize().unique())          # 観測のある日
    nd = days.groupby(days.index.month).sum()                          # 月ごとの観測日数
    yrs_m = pd.Series({m: nd[m]/ (366/12 if m==2 else 30.44) if False else nd[m]/ (calendar.monthrange(2001,m)[1]) for m in range(1,13)})  # 観測された「月」の数 ≒ 年数
    ev['m']=ev.t.dt.month; ev['h']=ev.t.dt.hour
    cm = ev.m.value_counts().reindex(range(1,13),fill_value=0)
    per_month = cm/yrs_m                                                 # 件/月(その月1か月あたり)
    yrs = (df.index[-1]-df.index[0]).days/365.25
    ch = ev.h.value_counts().reindex(range(24),fill_value=0)
    ax=axs[r,0]; ax.bar(range(1,13), per_month.values, color='#557799'); ax.set_xticks(range(1,13))
    for i,(v,c) in enumerate(zip(per_month.values, cm.values)): ax.text(i+1, v, str(c), ha='center', va='bottom', fontsize=7)
    ax.set_title(f'{name}: events per month (label = total count)'); ax.set_xlabel('month'); ax.set_ylabel('events / month')
    ax=axs[r,1]; ax.bar(range(24), ch.values/yrs, color='#775533'); ax.set_xticks(range(0,24,2)); ax.set_title(f'{name}: events per year by hour (JST)'); ax.set_xlabel('hour'); ax.set_ylabel('events / year')
    ax=axs[r,2]
    for s,ms in SEAS3.items():
        e = ev[ev.m.isin(ms)]; nyr = sum(yrs_m[m] for m in ms)/len(ms)    # その季節の年数相当
        h = e.h.value_counts().reindex(range(24),fill_value=0)/nyr
        ax.plot(range(24), h.values, 'o-', ms=3, color=COL[s], label=f'{s} (n={len(e)})')
    ax.set_xticks(range(0,24,2)); ax.legend(); ax.set_title(f'{name}: hourly, by season (events / year)'); ax.set_xlabel('hour')
    ax=axs[r,3]
    M = np.zeros((12,24))
    for m,h in zip(ev.m,ev.h): M[m-1,h]+=1
    M = M/ yrs_m.values[:,None]
    im=ax.imshow(M, aspect='auto', cmap='viridis'); ax.set_yticks(range(12)); ax.set_yticklabels(range(1,13)); ax.set_xticks(range(0,24,2))
    ax.set_xlabel('hour (JST)'); ax.set_ylabel('month'); ax.set_title(f'{name}: month x hour (events / month-hour)'); fig.colorbar(im, ax=ax)
    rows.append((name, per_month, ch/yrs, cm, ch))
fig.tight_layout(); fig.savefig(f'{O}/frequency.png', dpi=90)
L=[]
for name,pm,hy,cm,ch in rows:
    L += [f'## {name}', '月別 件/月: '+', '.join(f'{m}月:{v:.2f}' for m,v in pm.items()),
          '時別 件/年: '+', '.join(f'{h}時:{v:.2f}' for h,v in hy.items()),
          f'最頻月 {pm.idxmax()}月 ({pm.max():.2f}件/月), 最頻時 {hy.idxmax()}時 ({hy.max():.2f}件/年); 日中(10-19時)の割合 {ch.loc[10:19].sum()/ch.sum()*100:.0f}%', '']
open(f'{O}/frequency.md','w').write('\n'.join(L)); print('\n'.join(L))
