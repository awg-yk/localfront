"""気象庁「日々の天気図」の月ごとの PDF(拡大版 YYYYMM.pdf、毎日9時)から、天気図を1日ずつ切り出して <出力>/<UTC の YYYYMMDDHH>.png にする(make_viewer_charts.py の追加フォルダ)。国会図書館の天気図がない2022年10月以降に使う。
各ページは3列×3段で、1ページ目の左上だけが表題。図の枠を探して上から順に1日、2日…とする。枠の数が月の日数と違えば止める。
PDF: https://www.data.jma.go.jp/yoho/hibiten/index.html(保存先のファイル名は YYYYMM.pdf)
使い方: python3 -I make_viewer_charts_jma.py <PDF のフォルダ> <出力フォルダ>"""
import sys, os, glob, calendar, tempfile, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import numpy as np
from scipy import ndimage
from PIL import Image
P, O = sys.argv[1:3]


def month(f):
    y, m = int(os.path.basename(f)[:4]), int(os.path.basename(f)[4:6]); im = []
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(['pdftoppm', '-r', '360', '-png', f, f'{t}/p'], check=True, stderr=subprocess.DEVNULL)   # 本文の文字が出ない PDF があるが、天気図は線なので影響しない
        for g in sorted(glob.glob(f'{t}/p*.png')):
            I = Image.open(g).convert('RGB'); a = np.asarray(I.convert('L')) < 140; B = []
            for s in ndimage.find_objects(ndimage.label(a, np.ones((3, 3)))[0]):   # 枠は、つながった黒い線のうち大きなもの
                h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
                if 780 < w < 940 and 800 < h < 970:   # 2024年から枠が少し大きい
                    B.append((round(s[0].start / 400), s[1].start, s))
            for _, _, s in sorted(B, key=lambda b: b[:2]): im.append(I.crop((s[1].start, s[0].start, s[1].stop, s[0].stop)))
    n = calendar.monthrange(y, m)[1]
    if len(im) != n: return f'{y}-{m:02d}: 枠 {len(im)} / {n} 日'
    for d, i in enumerate(im): i.save(f"{O}/{datetime(y, m, d + 1):%Y%m%d}00.png")   # 9時(日本時)= 0時(UTC)
    return f'{y}-{m:02d}: {n} 日 {im[0].size}'


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True)
    with ProcessPoolExecutor(4) as p: print('\n'.join(p.map(month, sorted(glob.glob(f'{P}/[0-9]*.pdf')))))
