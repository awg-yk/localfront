"""羽田・成田のzipを読み込み、風向急変を抽出して保存する(最初に1回実行する)。

使い方:
    python3 run_detect.py <zipのあるフォルダ> <出力フォルダ>
    例: python3 run_detect.py ../data ../out/data

出力(出力フォルダ内):
    haneda_clean.pkl / narita_clean.pkl   整形済みの10分値(他のスクリプトが読み込む)
    haneda_events.csv / narita_events.csv 急変事例の一覧(detect.detect の出力)
"""
import sys, pandas as pd
from load import load
from detect import detect

D = sys.argv[1]   # zip のあるフォルダ
O = sys.argv[2]   # 出力フォルダ

for name, f in [('haneda', '羽田10分値.zip'), ('narita', '成田10分値.zip')]:
    df = load(f'{D}/{f}')       # 読み込み・整形
    ev = detect(df)             # 急変の抽出(閾値は detect の既定値: 90°, 5 m/s, 30分)
    df.to_pickle(f'{O}/{name}_clean.pkl')
    ev.to_csv(f'{O}/{name}_events.csv', index=False)
    ev3 = detect(df, min_ws=3.0)  # 風速条件を3 m/sにした版(先生との相談で追加)。図のスクリプトには環境変数 SUF=_ws3 で渡す
    ev3.to_csv(f'{O}/{name}_events_ws3.csv', index=False)
    # 件数と、年あたりの件数を表示して確認する
    print(name, df.index.min(), df.index.max(), 'events', len(ev),
          'per year', round(len(ev) / ((df.index.max() - df.index.min()).days / 365.25), 1))
