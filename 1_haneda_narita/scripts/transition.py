"""季節別の風向遷移ヒートマップ(急変前の風向 → 急変後の風向、16方位)。

使い方: python3 transition.py <データフォルダ(out/data)> [<PNG出力先>]

対象: 急変事例(*_events.csv)。急変の開始時刻の月で、次の4季節に分ける。
    MAM = 3〜5月 / JJA = 6〜8月 / SON = 9〜11月 / DJF = 12・1・2月(気象学の標準的な4区分)
図の見方:
    縦軸 = 急変前の平均風向、横軸 = 急変後の平均風向(どちらも風が吹いてくる向き、16方位)。
    セルの数字と色 = その組み合わせの事例件数。
出力: transition_haneda.png, transition_narita.png
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = sys.argv[1]
SUF = os.environ.get('SUF', '')     # 例: SUF=_ws3 なら *_events_ws3.csv を読み、図のファイル名にも付ける(風速条件3 m/s版)
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, '..', 'figures')
os.makedirs(FIG, exist_ok=True)

LAB = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
SEAS4 = {'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11], 'DJF': [12, 1, 2]}   # 表示順は春夏秋冬
K = 16                      # 方位の数
STEP = 360 / K              # 1方位の幅(22.5°)

for name in ['haneda', 'narita']:
    ev = pd.read_csv(f'{O}/{name}_events{SUF}.csv', parse_dates=['t'])
    ev['m'] = ev.t.dt.month   # 急変の開始時刻の月(季節の判定に使う)

    # 平均風向(連続値の角度)を最も近い16方位の番号(0=N, 1=NNE, ... 15=NNW)に丸める。
    # 360°に近い値は 16 になるので % K で 0(N) に戻す。
    bk = (np.round(ev.before_dir / STEP).astype(int)) % K   # 急変前の方位番号
    ak = (np.round(ev.after_dir / STEP).astype(int)) % K    # 急変後の方位番号

    fig, axs = plt.subplots(1, len(SEAS4), figsize=(24, 6.6))
    for ax, (sn, ms) in zip(axs, SEAS4.items()):
        k = ev.m.isin(ms).values                  # この季節の事例だけを選ぶマスク
        # 遷移行列 M[前の方位, 後の方位] に件数を数え上げる
        M = np.zeros((K, K), int)
        for b, a in zip(bk[k], ak[k]):
            M[b, a] += 1
        ax.imshow(M, cmap='Blues')
        ax.set_xticks(range(K)); ax.set_yticks(range(K))
        ax.set_xticklabels(LAB, fontsize=6, rotation=90); ax.set_yticklabels(LAB, fontsize=6)
        ax.set_xlabel('after'); ax.set_ylabel('before'); ax.set_title(f'{sn} (n={k.sum()})')
        # 件数が1以上のセルに数字を書く(色が濃いセルは白文字にして読みやすくする)
        for i in range(K):
            for j in range(K):
                if M[i, j]:
                    ax.text(j, i, M[i, j], ha='center', va='center', fontsize=6,
                            color='w' if M[i, j] > M.max() / 2 else 'k')
    fig.suptitle(f'{name}: transition matrix (before -> after, {K} points, from-direction)' + ('   [after-wind >= 3 m/s]' if SUF == '_ws3' else ''))
    fig.tight_layout()
    fig.savefig(f'{FIG}/transition_{name}{SUF}.png', dpi=90); plt.close(fig)
