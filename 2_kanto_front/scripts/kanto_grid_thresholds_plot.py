"""しきい値の根拠を示す図(kanto_grid_thresholds.py の集計 thresholds_raw.npz から)。
  thr_gradient.png : 温度傾度の分布と上位5%の位置。夜と昼の違い。
  thr_length_wind.png: 候補の前線ラインの長さと風の差の分布。50 km と 2 m/s の位置。
  thr_sensitivity.png: しきい値の組み合わせ(上位10・5・3%、長さ30・50・80 km、風の差1・2・3 m/s)ごとの
                       1冬あたりの事例数と、2023/24冬の目視ラベルとの一致(条件の決定には使っていない)。
使い方: python3 kanto_grid_thresholds_plot.py <data フォルダ> <figures フォルダ>
"""
import sys, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kanto_grid_cells import event_spans

O, FIG = sys.argv[1], sys.argv[2]
d = np.load(f'{O}/thresholds_raw.npz'); hist, bins, runs, thrs = d['hist'], d['bins'], d['runs'], d['thrs']
x = (bins[:-1] + bins[1:]) / 2


def exceed(h):
    """各値以上の割合(%)。"""
    c = h[::-1].cumsum()[::-1]; return c / h.sum() * 100


def pct_value(h, p):
    """上位 p% の境目。0.5刻みの度数分布なので、刻みの間は直線で内挿する(端で読むと最大0.5高く出る)。"""
    e = exceed(h); return float(np.interp(-p, -e, bins[:-1]))


# ---- 図1 温度傾度 ----
H = hist.sum(0); NIGHT = list(range(18, 24)) + list(range(0, 6)); DAY = list(range(9, 17))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].bar(x, H / H.sum() * 100 / 0.5, width=0.5, color='#7799bb')
for p, c in ((50, 'gray'), (10, 'C2'), (5, 'C3'), (3, 'C1'), (1, 'C4')):
    v = pct_value(H, p); ax[0].axvline(v, color=c, ls='--'); ax[0].text(v + 0.5, ax[0].get_ylim()[1] * (0.9 - 0.08 * [50, 10, 5, 3, 1].index(p)), f'top {p}%: {v:.1f}', color=c, fontsize=9)
ax[0].set_xlim(0, 60); ax[0].set_xlabel('temperature gradient G (C/100 km)'); ax[0].set_ylabel('% per (C/100 km)')
ax[0].set_title(f'Distribution of G, all winter hours x grid points (n = {H.sum() / 1e6:.1f} million)', fontsize=10)
for hrs, lab, c in ((range(24), 'all hours', 'k'), (NIGHT, 'night 18-05 JST', 'C0'), (DAY, 'day 09-16 JST', 'C3')):
    ax[1].plot(x, exceed(hist[list(hrs)].sum(0)), color=c, label=lab)
v5 = pct_value(H, 5); ax[1].axvline(v5, color='C3', ls='--'); ax[1].axhline(5, color='gray', ls=':')
ax[1].text(v5 + 1, 30, f'threshold {v5:.1f} C/100 km\n(= top 5% of all hours)', color='C3', fontsize=9)
ax[1].set_yscale('log'); ax[1].set_xlim(0, 60); ax[1].set_ylim(0.05, 100); ax[1].legend(fontsize=9)
ax[1].set_xlabel('temperature gradient G (C/100 km)'); ax[1].set_ylabel('% of grid points with G at or above this value')
ax[1].set_title('Exceedance: at night G is larger, so the single threshold favours night', fontsize=10)
fig.tight_layout(); fig.savefig(f'{FIG}/1_method/thr_gradient.png', dpi=90); plt.close(fig)

# ---- 図2 長さと風の差 ----
tt = pd.to_datetime(runs[:, 0].astype('int64')); R = pd.DataFrame(dict(t=tt, thr=runs[:, 1], L=runs[:, 2], G=runs[:, 3], dv=runs[:, 4]))
R['night'] = R.t.dt.hour.isin(NIGHT)
r5 = R[np.isclose(R.thr, 22.6)]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
ax[0].hist(r5.L, bins=np.arange(30, 300, 5), color='#7799bb'); ax[0].axvline(50, color='C3', ls='--')
ax[0].text(52, ax[0].get_ylim()[1] * 0.85, '50 km\n(2-3 x station spacing ~20 km)', color='C3', fontsize=9)
ax[0].set_xlabel('length of candidate front line (km)'); ax[0].set_ylabel('number of line segments'); ax[0].set_title('Line length (G >= 22.6, length >= 30 km)', fontsize=10)
r50 = r5[r5.L >= 50]
b = np.arange(-8, 12.5, 0.5)
ax[1].hist([r50.dv[r50.night], r50.dv[~r50.night]], bins=b, stacked=True, color=['C0', 'C3'], label=['night 18-05', 'day 06-17'])
ax[1].axvline(2, color='k', ls='--'); ax[1].axvline(0, color='gray', ls=':')
ax[1].text(2.3, ax[1].get_ylim()[1] * 0.85, 'dv = 2 m/s\n(warm side S wind +1,\n cold side N wind -1)', fontsize=9)
ax[1].set_xlabel('wind difference dv = Vs(warm side) - Vs(cold side) (m/s)'); ax[1].set_ylabel('number of lines'); ax[1].legend(fontsize=9)
ax[1].set_title('Wind difference across lines (G >= 22.6, length >= 50 km)', fontsize=10)
# 風の差がほぼない(|dv|<1)ラインが夜に多い = 風の弱い夜の内陸の冷え込み
for lab, sub, c in (('night', r50[r50.night], 'C0'), ('day', r50[~r50.night], 'C3')):
    th = np.arange(-2, 6.01, 0.25); ax[2].plot(th, [(sub.dv >= v).mean() * 100 for v in th], color=c, label=lab)
ax[2].axvline(2, color='k', ls='--'); ax[2].set_xlabel('dv threshold (m/s)'); ax[2].set_ylabel('% of lines kept'); ax[2].legend(fontsize=9)
ax[2].set_title('Lines kept as the dv threshold rises', fontsize=10)
fig.tight_layout(); fig.savefig(f'{FIG}/1_method/thr_length_wind.png', dpi=90); plt.close(fig)

# ---- 図3 感度 ----
idx = pd.DatetimeIndex([t for y in range(2009, 2025) for t in pd.date_range(f'{y}-12-01 01:00', f'{y+1}-03-01 00:00', freq='h') if t.month in (12, 1, 2)])
L = pd.read_csv(f'{O}/front_event_labels.csv'); lab = [(pd.Timestamp(str(dd)[:10]).date(), l) for dd, l in zip(L.date, L.label)]
nfr = sum(1 for _, l in lab if l == 'front'); nnf = sum(1 for _, l in lab if l == 'not_front')
w24 = (idx >= '2023-12-01') & (idx < '2024-03-01')
res = {}
for top, thr in zip((10, 5, 3), thrs):
    for Lm, dvm in itertools.product((30, 50, 80), (1.0, 2.0, 3.0)):
        ok = R[np.isclose(R.thr, thr) & (R.L >= Lm) & (R.dv >= dvm)]
        f = pd.Series(idx.isin(ok.t.unique()), index=idx); sp = event_spans(f)
        sp24 = event_spans(f[w24]); ds = {dd.date() for s, e in sp24 for dd in pd.date_range(s.normalize(), e.normalize())}
        res[(top, Lm, dvm)] = (len(sp) / 16, sum(1 for dd, l in lab if l == 'front' and dd in ds), sum(1 for dd, l in lab if l == 'not_front' and dd in ds))
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8)); vmax = max(v[0] for v in res.values())
for ax, dvm in zip(axs, (1.0, 2.0, 3.0)):
    M = np.array([[res[(top, Lm, dvm)][0] for Lm in (30, 50, 80)] for top in (10, 5, 3)])
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=vmax)
    for i, top in enumerate((10, 5, 3)):
        for j, Lm in enumerate((30, 50, 80)):
            e, a, nf = res[(top, Lm, dvm)]; bold = (top, Lm, dvm) == (5, 50, 2.0)
            ax.text(j, i, f'{e:.1f}/winter\nfront {a}/{nfr}\nnot-front {nf}/{nnf}', ha='center', va='center', fontsize=9,
                    color='k' if M[i, j] < 0.6 * vmax else 'w', fontweight='bold' if bold else 'normal')
            if bold: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec='C3', lw=3))
    ax.set_xticks(range(3)); ax.set_xticklabels(['30 km', '50 km', '80 km']); ax.set_yticks(range(3)); ax.set_yticklabels([f'top {t}%\n({v:.1f})' for t, v in zip((10, 5, 3), thrs)])
    ax.set_xlabel('minimum line length'); ax.set_title(f'wind difference >= {dvm:g} m/s', fontsize=10)
fig.suptitle('Sensitivity: events per winter (16 winters) and agreement with visual labels of winter 2023/24 (labels were NOT used to choose).  Red box = chosen', fontsize=10)
fig.tight_layout(); fig.savefig(f'{FIG}/1_method/thr_sensitivity.png', dpi=90); plt.close(fig)
pd.DataFrame([dict(top=k[0], L_min=k[1], dv_min=k[2], events_per_winter=round(v[0], 2), front_hit=v[1], not_front_hit=v[2]) for k, v in res.items()]).to_csv(f'{O}/thr_sensitivity.csv', index=False)
print('ok')
