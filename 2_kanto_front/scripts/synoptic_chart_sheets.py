"""総観規模の前線の目視確認のために、事例ごとに天気図(国会図書館の天気図、9時・21時 JST)の日本付近を切り出して横に並べる。
使い方: python3 synoptic_chart_sheets.py <data> <天気図jpgのフォルダ> <出力フォルダ> [事例番号,...](省略時は手がかり2個以上)
"""
import sys, os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
D, J, O = sys.argv[1:4]; F = {f[3:13]: f for f in os.listdir(J)}; os.makedirs(O, exist_ok=True)
c = pd.read_csv(f'{D}/synoptic_clues.csv', parse_dates=['start', 'end']); x = c[c.event.isin(map(int, sys.argv[4].split(',')))] if len(sys.argv) > 4 else c[c.n_clues >= 2]
BOX = (620, 400, 1240, 900); KANTO = (933, 683); W, H = BOX[2] - BOX[0], BOX[3] - BOX[1]; ft = ImageFont.truetype('/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf', 26)
for r in x.itertuples():
    T = pd.date_range((r.start - pd.Timedelta('9h')).floor('12h'), (r.end - pd.Timedelta('9h')).ceil('12h'), freq='12h'); T = [t for t in T if t.strftime('%Y%m%d%H') in F]
    if not T: continue
    m = Image.new('RGB', (W * len(T) + 6 * (len(T) - 1), H + 40), 'white'); d = ImageDraw.Draw(m)
    for i, t in enumerate(T):
        im = Image.open(f"{J}/{F[t.strftime('%Y%m%d%H')]}").convert('RGB').crop(BOX); q = ImageDraw.Draw(im); a, b = KANTO[0] - BOX[0], KANTO[1] - BOX[1]; q.ellipse((a - 26, b - 26, a + 26, b + 26), outline=(0, 110, 255), width=3)
        m.paste(im, (i * (W + 6), 40)); j = t + pd.Timedelta('9h'); inn = r.start <= j <= r.end; d.text((i * (W + 6) + 8, 6), f'No.{r.event}  {j:%Y/%m/%d} {j.hour}時' + (' (前線あり)' if inn else ''), font=ft, fill=(190, 40, 0) if inn else 'black')
    m.save(f'{O}/{r.event}.jpg', quality=88); print(r.event, len(T), r.start, r.end, f'A{int(r.A)}B{int(r.B)}C{r.C}')
