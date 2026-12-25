"""ビューアに並べる、事例の前後の地上天気図(9時・21時)を作る。
事例ごとに、開始より前の最後の1枚から、終了より後の最初の1枚までを縦につないで ch_<No>.webp にし、日時(日本時)の一覧を charts.json に書く。
天気図: awg-yk/weather-pattern-classification-data(国立国会図書館デジタルコレクションの気象庁天気図、2000-01〜2022-09)。図の枠の中だけを切り出す。色を減らすと前線の赤・青が消えるので、WebP(色を残す圧縮)にする。
2022年10月以降は、気象庁「日々の天気図」から切り出したもの(毎日9時だけ。make_viewer_charts_jma.py)を <追加フォルダ>/<UTC の YYYYMMDDHH>.png に置いて使う。
ch_*.webp は大きいのでリポジトリには入れない(このスクリプトで作り直せる)。
使い方: python3 make_viewer_charts.py <viewer> <天気図のフォルダ jpg> <ch_*.webp の出力フォルダ> [追加フォルダ]"""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from PIL import Image
V, R, O = sys.argv[1:4]; X = sys.argv[4] if len(sys.argv) > 4 else None
BOX = (319, 56, 1364, 1134); W, H = 800, 825; h = pd.Timedelta('1h')
F = {f[3:13]: f'{R}/{f}' for f in os.listdir(R) if f.endswith('.jpg')}; XF = {f[:10]: f'{X}/{f}' for f in os.listdir(X)} if X else {}


K = pd.DatetimeIndex(sorted(pd.to_datetime(list({**F, **XF}), format='%Y%m%d%H')))   # 天気図のある日時(UTC)


def times(e):
    """開始より前の最後の1枚から、終了より後の最初の1枚まで(25時間より離れたものは使わない)"""
    a = pd.Timestamp(e['start']) - 9 * h; b = a + (e['dur'] - 1) * h; T = K[max(K.searchsorted(a) - 1, 0):K.searchsorted(b, 'right') + 1]
    return [t for t in T if a - 25 * h <= t <= b + 25 * h]


def one(e):
    T = times(e)
    if not T: return e['id'], []
    o = Image.new('RGB', (W, H * len(T)), 'white')
    for i, t in enumerate(T):
        k = t.strftime('%Y%m%d%H'); im = Image.open(XF[k]).convert('RGB') if k in XF else Image.open(F[k]).convert('RGB').crop(BOX); o.paste(im.resize((W, H), Image.LANCZOS), (0, H * i))
    o.save(f"{O}/ch_{e['id']}.webp", quality=50, method=4); return e['id'], [(t + 9 * h).strftime('%Y-%m-%d %H') for t in T]


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True); M = json.load(open(f'{V}/events.json'))['events']
    with ProcessPoolExecutor(4) as p: C = {i: t for i, t in p.map(one, M, chunksize=4) if t}
    json.dump(C, open(f'{V}/charts.json', 'w'), separators=(',', ':')); s = [os.path.getsize(f'{O}/ch_{i}.webp') for i in C]
    print(len(C), '/', len(M), '事例', sum(map(len, C.values())), '枚', round(sum(s) / 1e6, 1), 'MB、最大', round(max(s) / 1e6, 2), 'MB'); print('300事例のうち天気図なし', sum(e['id'] <= 300 and e['id'] not in C for e in M))
