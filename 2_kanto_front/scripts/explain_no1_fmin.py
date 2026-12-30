"""No.1(2009-11-04)の20〜23時の、案(真ん中は F、両端は温度傾度)の線。上 = F ≥ 1、下 = F > 0(2026-12-30、ユーザー「F>0 の条件で考え直したい」。採用していない)。
使い方: python3 explain_no1_fmin.py <hourly.pkl> <地点.csv> <data> <F≥1 の候補.pkl> <F>0 の候補.pkl> <出力.png>"""
import sys, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14})
import kanto_grid as K, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_gradient_line_test as GL, kanto_profile_runs as PR, kanto_front_line as FL
if __name__ == '__main__':
    f = PR.flags(sys.argv[3]); HF = f.index; on = (f.sea_cho | f.sea_tat).values; H = pd.date_range('2009-11-04 20:00', periods=4, freq='h'); G = GL.setup(sys.argv[1], sys.argv[2], H); xy = G['xy']; RT.C = dict(xy=xy, mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); fig, ax = plt.subplots(2, 4, figsize=(23, 13))
    for r, (nm, fm, cp) in enumerate((('F≧1', 1, sys.argv[4]), ('F>0', 0, sys.argv[5]))):
        C = pickle.load(open(cp, 'rb'))
        with Pool(3) as p_: S = PR.choose(C, on, p_)
        for c, t in enumerate(H):
            a = ax[r, c]; F, p, W = RM.fields(c); k = HF.get_loc(t); Z = np.nan_to_num(p['H'], nan=-9); a.contourf(K.GX, K.GY, Z, [0, 1, 99], colors=['#f3ddb0', '#b9a3d6']) if fm == 0 else a.contourf(K.GX, K.GY, Z, [1, 99], colors=['#b9a3d6']); q = C[k][S[k][0]]['q'] if k in S and S[k][2] == 1 else None
            if q is not None: a.plot(*q.T, color='w', lw=7, zorder=5); a.plot(*q.T, color='#d0021b', lw=4.5, zorder=6)
            for (x, y), T in zip(xy, RT.C['T'][c]):
                if np.isfinite(T) and -96 < y < 32 and -52 < x < 72: a.text(x, y, f'{T:.1f}', ha='center', va='center', fontsize=11, clip_on=True, zorder=7, bbox=dict(boxstyle='round,pad=.1', fc='w', ec='#888', lw=.6, alpha=.9))
            a.barbs(xy[:, 0], xy[:, 1] - 4, G['U'][c] * 2, G['V'][c] * 2, length=5.5, linewidth=.9, zorder=8, clip_on=True); a.set(xlim=(-55, 75), ylim=(-100, 35), aspect='equal', xticks=[], yticks=[]); a.set_title(f"{nm}  {t:%-H時}{'' if q is not None else '  線なし'}", fontsize=17)
    fig.suptitle('No.1(2009年11月4日) 赤 = 案の線、紫 = Fが1以上、黄 = Fが0〜1、数字 = 気温(℃)', fontsize=19); fig.tight_layout(rect=(0, 0, 1, .97), h_pad=2); fig.savefig(sys.argv[6], dpi=66, facecolor='white')
