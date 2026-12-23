"""試し(2026-12-23、ユーザーの提案): 熊谷の冷気層が厚い事例を ①CAD(線の両側の風の差が東西成分 > 南北成分) ②総観規模の前線(300〜3000 m の風向が反時計回り) ③冬型(どちらでもない。北西の風)に分け、②だけを外す。
使い方: python3 kanto_cold_layer_three_types_test.py <..._features.py の出力 three.csv> <data>"""
import sys
import pandas as pd
Y = pd.read_csv(sys.argv[1], index_col=0, parse_dates=['start', 'end']); B = pd.read_csv(f'{sys.argv[2]}/trial/event_exclusions.csv').set_index('event').index
cold = [41, 63, 72, 153, 187, 189, 190, 207]; pool = Y.index.isin(B) | Y.index.isin(cold); N = Y[pool]; cad = Y.de > Y.dv   # pool = 東風の条件まで(冷気層の条件の前)
G = {'総観19': Y.truth == '総観', '局地25': Y.truth == '局地', '局地?7': Y.truth == '局地?', 'CAD18': Y.cadx & Y.now, '伏せ:近い10': Y.near == True, '伏せ:遠い12': Y.near == False, '検出(東風の条件のあと)': pd.Series(pool, Y.index)}; print({k: int(v.sum()) for k, v in G.items()})
print('①の目印(東西の差 > 南北の差)', {k: int((cad & v).sum()) for k, v in G.items()}, 'うち厚さ900m', {k: (int((cad & v & (Y.s900 >= .5)).sum()), int((v & (Y.s900 >= .5)).sum())) for k, v in G.items()}); rows = {}
for h in (0, 600, 900, 1200):
    th = Y[f's{h}'] >= .5 if h else pd.Series(True, Y.index)
    for t in (-20, -30, -40): o = th & ~cad & (Y.turn <= t); rows[f'厚さ{h}m以上・回り{t}°以下'] = {**{k: int((o & v).sum()) for k, v in G.items()}, '番号': [e for e in Y.index[o] if pool[Y.index.get_loc(e)]]}
pd.options.display.width = 330; pd.options.display.max_colwidth = 150; print(pd.DataFrame(rows).T.to_string())
for h in (600, 900):
    th = (Y[f's{h}'] >= .5) & pool; a = th & cad; b = th & ~cad & (Y.turn <= -30); c = th & ~a & ~b; print(f'\n厚さ{h}m以上', int(th.sum()), '①', int(a.sum()), Y.index[a].tolist(), '②', int(b.sum()), Y.index[b].tolist(), '③', int(c.sum()), Y.index[c].tolist()); print('③の判定', Y[c].truth.dropna().to_dict(), ' ①の判定', Y[a].truth.dropna().to_dict(), ' ①でCADと重ならない', Y.index[a & ~Y.cadx].tolist())
    print('下層の風向の中央値 ②', Y[b].low.median(), '③', Y[c].low.median(), ' 新潟−銚子 ②', round(Y[b].nc.median(), 1), '③', round(Y[c].nc.median(), 1))
print('CAD18の de>dv でないもの', Y[Y.cadx & Y.now & ~cad][['de', 'dv', 'turn', 's600', 's900']].round(1).to_string()); print('総観19の厚さと回り', Y[Y.truth == '総観'][['s600', 's900', 'turn', 'de', 'dv', 'now']].round(1).to_string())
