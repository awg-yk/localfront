"""格子法の前線検出を、2009/10〜2024/25 の16冬(12〜2月)すべてに当てはめ、毎時の結果と事例を1つのCSVにまとめる。
使い方: python3 kanto_grid_run_all.py <hourly.pkl> <stations.csv> <出力フォルダ>
"""
import sys, pickle
import pandas as pd
import kanto_grid_detect as D
from kanto_front_hourly import load_stations

A = pickle.load(open(sys.argv[1], 'rb')); S = load_stations(sys.argv[2]); O = sys.argv[3]
Hs = []; Es = []
for y in range(2009, 2025):
    H = D.hourly_fronts(A, S, f'{y}-12-01 01:00', f'{y+1}-03-01 00:00')
    H = H[H.index.month.isin([12, 1, 2])]
    E = D.events(H); E['winter'] = f'{y}/{(y+1)%100:02d}'
    Hs.append(H); Es.append(E)
    print(y, '前線ありの時間', int(H.front.sum()), '事例', len(E), flush=True)
pd.concat(Hs).to_csv(f'{O}/grid_front_hourly_all.csv')
pd.concat(Es).to_csv(f'{O}/grid_front_events_all.csv', index=False)
