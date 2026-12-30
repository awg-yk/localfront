"""No.1(2009-11-04)の21時・22時に、千葉県北部の F ≥ 1 の領域に線が引かれない理由の図(2026-12-30、ユーザーの質問)。上 = 今の方法、下 = 「両端を延ばす」案。
使い方: python3 explain_no1_north.py <hourly.pkl> <地点.csv> <data> <order.pkl(kanto_ends_order_test.py の出力)> <出力.png>"""
import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family': 'IPAGothic', 'font.size': 14})
import kanto_grid as K, kanto_front_line as FL, kanto_region_line_test as RT, kanto_region_mean_test as RM, kanto_weighted_line_test as WL, kanto_gradient_line_test as GL, kanto_profile_runs as PR
H = pd.date_range('2009-11-04 20:00', periods=4, freq='h'); G = GL.setup(sys.argv[1], sys.argv[2], H); xy = G['xy']; N = G['N']; RT.C = dict(xy=xy, mask=G['mask'], **{k: G[k].astype(float) for k in 'TVU'}); RT.A, RT.B, RT.DS, RT.H = G['A'], G['B'], G['DS'], H; PK = FL.picks(sys.argv[3]); C, S, _ = pickle.load(open(sys.argv[4], 'rb'))['観測値 先に延ばす']; HF = PR.flags(sys.argv[3]).index
fig, ax = plt.subplots(2, 2, figsize=(15, 15))
for c, t in enumerate(H[1:3]):
    i = H.get_loc(t); F, p, W = RM.fields(i); cand = [m for m in FL.candidates(p) if m['c'] == 12.0]; Z = WL.center(p['T'], W, (20,)) - p['T'] + F[0]; P = [m for m in FL.trace(p, Z, 0, 40, '南', False) if m['xy'][:, 1].mean() < 25 and m['xy'][:, 0].mean() > -20]; k = HF.get_loc(t)
    for r in (0, 1):
        a = ax[r, c]; a.pcolormesh(K.GX, K.GY, np.ma.masked_less(np.ma.masked_invalid(p['H']), FL.FMIN), cmap='Purples', vmin=-4, vmax=18); L = []
        if r == 0:
            if cand: L.append((cand[0]['xy'], '#777', '--', '使われなかった線(12.0 ℃の等温線)'))
            if t in PK: L.append((FL.lines(*F, 0, pick=PK[t])[0]['xy'], 'k', '-', '今の線'))
        else:
            for j, m in enumerate(P): L.append((m['xy'], '#8a2be2', '--', f"延ばす前の線(使われない)" if j == 0 else None)); q = m['xy'][len(m['xy']) // 2]; a.annotate(f"{m['len']:.0f} km", q, xytext=(10, -26), textcoords='offset points', color='#5a1b99', fontsize=15, zorder=9, bbox=dict(fc='w', ec='none', alpha=.8, pad=1))
            if k in S: L.insert(0, (C[k][S[k][0]]['q'], '#d0021b', '-', '先に延ばしてから判定した線'))
        for q, co, ls, lb in L: a.plot(*q.T, color=co, ls=ls, lw=6 if co == '#d0021b' else 4, label=lb, zorder=6, alpha=.75 if co == '#d0021b' else 1)
        for n, (x, y), T in zip(N, xy, RT.C['T'][i]):
            if np.isfinite(T): a.text(x, y, f'{n}\n{T:.1f}' if n in ('船橋', '千葉', '鉾田', '鹿嶋', '木更津', '牛久', '土浦', '佐倉') else f'{T:.1f}', ha='center', va='center', fontsize=11.5, clip_on=True, zorder=7, bbox=dict(boxstyle='round,pad=.12', fc='w', ec='#888', lw=.6, alpha=.9))
        a.set(xlim=(-50, 75), ylim=(-98, 27), aspect='equal', xticks=[], yticks=[]); a.set_title(f"{'今の方法' if r == 0 else '案(両端を延ばす)'}  {t:%-H時}", fontsize=17); a.legend(loc='lower right', fontsize=12, framealpha=1).set_zorder(20)
fig.suptitle('No.1(2009年11月4日)  紫の塗り = 前線形成関数が1以上、数字 = 気温(℃)', fontsize=17); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(sys.argv[5], dpi=70, facecolor='white')
