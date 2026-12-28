"""速さを、5 ℃以上の組と交わる前線ラインだけで計算したら、今(期間中のすべての線)とどう変わるか(試し、2026-12-28。採用していない)。kanto_speed.py の線を引く所だけを差し替えて動かす。
使い方: python3 kanto_speed_strong_lines_test.py <hourly.pkl> <地点.csv> <試し用の data> <図のフォルダ>"""
import sys, numpy as np
import kanto_front_line as FL
from kanto_common import load_stations
av = sys.argv[:]; sys.argv = ['x'] * 5 + ['D']; import kanto_pair5_test as Q; sys.argv = av
import kanto_speed as KS
base, step = FL.lines, {}
class KS_: pass


def strong(F, V, U, *a, **k):
    L = base(F, V, U, *a, **k)
    if not L: return L
    if not step: A, B = np.triu_indices(len(KS_.xy), 1); q = Q.pairs(KS_.xy); step.update(A=A[q], B=B[q], d=np.hypot(*(KS_.xy[A[q]] - KS_.xy[B[q]]).T))
    T = KS_.T5; A, B, d = step['A'], step['B'], step['d']; o = []
    for m in L:
        x = (T[A] - T[B]) * Q.sides(KS_.xy, A, B, m) / np.minimum(d, 10) * 10
        if np.nanmax(np.where(np.isfinite(x), np.round(x, 3), -9)) >= 5: o.append(m)
    return o


if __name__ == '__main__':
    src = open(KS.__file__).read(); a = '    runs = FL.lines(F, V, U, THR, L_MIN, types)\n'; assert src.count(a) == 1
    src = src.replace(a, '    KS_.T5 = T; KS_.xy = xy; runs = strong(F, V, U, THR, L_MIN, types)\n')
    exec(compile(src, KS.__file__, 'exec'), globals())     # 並列の計算が関数を見つけられるように、このファイルの中で動かす
