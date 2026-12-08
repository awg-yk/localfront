"""羽田・成田の風向急変が近い時刻に対応しているかを、日付ずらしの擬似事例(偶然)と比較する。共通期間のみ。"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = sys.argv[1]
h = pd.read_csv(f'{O}/haneda_events.csv', parse_dates=['t']); n = pd.read_csv(f'{O}/narita_events.csv', parse_dates=['t'])
t0, t1 = pd.Timestamp('2003-01-01'), pd.Timestamp('2025-12-01')   # 共通期間(日付ずらしの余白を見て末尾を少し削る)
h = h[(h.t>=t0)&(h.t<t1)].reset_index(drop=True); n = n[(n.t>=t0)&(n.t<t1)].reset_index(drop=True)
def mins(s): return ((s - t0).dt.total_seconds()/60).values
H, Nn = np.sort(mins(h.t)), mins(n.t)
def nearest_lag(a, b):        # a の各事例に対する b の最寄り事例との差 (b - a, 分)。b は昇順
    i = np.searchsorted(b, a); lo = b[np.clip(i-1,0,len(b)-1)]; hi = b[np.clip(i,0,len(b)-1)]
    d_lo, d_hi = lo-a, hi-a
    return np.where(np.abs(d_lo)<=np.abs(d_hi), d_lo, d_hi)
WIN = [0.5,1,2,3,6,12]          # 時間
def rates(a, b): L = np.abs(nearest_lag(a,b))/60; return np.array([(L<=w).mean() for w in WIN])
shifts = [k for k in range(-30,31) if k!=0]
def null(a, b):
    R = np.array([rates(a + k*1440, b) for k in shifts]); return R.mean(0), np.percentile(R,2.5,axis=0), np.percentile(R,97.5,axis=0)
obs_nh = rates(Nn, H); obs_hn = rates(np.sort(mins(h.t)), np.sort(Nn))
nul_nh = null(Nn, H); nul_hn = null(H, np.sort(Nn))
L=[f'共通期間 {t0.date()}〜{t1.date()}: 羽田 {len(h)} 件, 成田 {len(n)} 件', '']
for lab,obs,nul in [('成田の急変に対し羽田でも急変あり',obs_nh,nul_nh),('羽田の急変に対し成田でも急変あり',obs_hn,nul_hn)]:
    L.append(f'## {lab}'); L.append('窓(±h) 実測 偶然(平均) 偶然95%範囲 倍率')
    for w,o,m,lo,hi in zip(WIN,obs,nul[0],nul[1],nul[2]): L.append(f'±{w}h  {o*100:5.1f}%  {m*100:5.1f}%  [{lo*100:.1f}-{hi*100:.1f}]  x{o/m:.1f}')
    L.append('')
# 同日(暦日)に両方で急変があった日数
dh = set(h.t.dt.date); dn = set(n.t.dt.date); both = dh & dn
L.append(f'急変のあった日数: 羽田 {len(dh)}, 成田 {len(dn)}, 両方 {len(both)} (成田の日の {len(both)/len(dn)*100:.0f}%)')
rng = np.random.default_rng(0); allday = pd.date_range(t0,t1,freq='D')
exp = np.mean([len(dh & {d + pd.Timedelta(days=int(k)) for d in map(pd.Timestamp, dn)} ) for k in shifts]) if False else None
sh = [len(set(pd.Timestamp(d)+pd.Timedelta(days=k) for d in dn) & set(map(pd.Timestamp, dh))) for k in shifts]
L.append(f'  日付ずらしの偶然期待 両方の日 {np.mean(sh):.1f} 日 [{np.percentile(sh,2.5):.0f}-{np.percentile(sh,97.5):.0f}] (実測 {len(both)})')
# ペア一覧(±3h)
lag = nearest_lag(Nn, H); j = np.searchsorted(H, Nn+lag)
pairs = n.assign(lag_h=(lag/60)).query('abs(lag_h)<=3')   # 羽田 - 成田 (負=羽田が先)
pairs = pairs.assign(haneda_t=[t0+pd.Timedelta(minutes=float(H[min(max(np.searchsorted(H, a+l-1e-6),0),len(H)-1)])) for a,l in zip(mins(pairs.t), pairs.lag_h*60)])
pairs[['t','haneda_t','lag_h','before_dir','after_dir','dtemp']].to_csv(f'{O}/pairs_within3h.csv', index=False)
L.append(f'±3h以内のペア {len(pairs)} 件, 時間差(羽田-成田) 中央値 {pairs.lag_h.median()*60:.0f} 分, 羽田先行 {(pairs.lag_h<0).mean()*100:.0f}%')
open(f'{O}/pairing.md','w').write('\n'.join(L)); print('\n'.join(L))

fig, ax = plt.subplots(1,3, figsize=(18,5))
bins = np.arange(-12,12.01,0.5)
lagN = nearest_lag(Nn, H)/60
ax[0].hist(lagN, bins=bins, color='#557799', label='observed')
nl = np.mean([np.histogram(nearest_lag(Nn+k*1440, H)/60, bins=bins)[0] for k in shifts], axis=0)
ax[0].step(bins[:-1], nl, where='post', color='r', label='chance (date-shifted, mean)')
ax[0].set_xlabel('Haneda - Narita onset (h)  (negative: Haneda first)'); ax[0].set_ylabel('# Narita events'); ax[0].set_title('Nearest Haneda event for each Narita event'); ax[0].legend()
for a_,(lab,obs,nul) in zip(ax[1:],[('Narita event -> Haneda event within window',obs_nh,nul_nh),('Haneda event -> Narita event within window',obs_hn,nul_hn)]):
    a_.plot(WIN, obs*100, 'o-', label='observed'); a_.plot(WIN, nul[0]*100, 's--', color='r', label='chance (mean)')
    a_.fill_between(WIN, nul[1]*100, nul[2]*100, color='r', alpha=.15, label='chance 95%')
    a_.set_xscale('log'); a_.set_xticks(WIN); a_.set_xticklabels(WIN); a_.set_xlabel('window (+-h)'); a_.set_ylabel('% of events with a partner'); a_.set_title(lab, fontsize=10); a_.legend()
fig.tight_layout(); fig.savefig(f'{O}/pairing.png', dpi=90)
