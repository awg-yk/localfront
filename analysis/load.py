"""10分値の読み込み・整形。羽田/成田のzipを直接読む。"""
import zipfile, io
import numpy as np, pandas as pd

DIRS = ['北','北北東','北東','東北東','東','東南東','南東','南南東',
        '南','南南西','南西','西南西','西','西北西','北西','北北西']
DEG = {d: i*22.5 for i, d in enumerate(DIRS)}
COLS = ['t','rain','temp','rh','ws','wd','gs','gd','sun']

def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r'[^0-9.\-]', '', regex=True), errors='coerce')

def load(zip_path):
    frames = []
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            if n.endswith('.csv'):
                frames.append(pd.read_csv(io.BytesIO(z.read(n)), encoding='utf-8-sig',
                                          na_values=['///'], dtype=str))
    d = pd.concat(frames); d.columns = COLS
    d['t'] = pd.to_datetime(d['t'])
    d = d.drop_duplicates('t').set_index('t').sort_index()
    out = pd.DataFrame(index=pd.date_range(d.index.min(), d.index.max(), freq='10min'))
    for c in ['rain','temp','ws']:
        out[c] = _num(d[c])
    w = d['wd'].astype(str).str.replace(r'[\s)]', '', regex=True)   # 品質フラグ ")" を除去
    out['wdir'] = w.map(DEG)          # 静穏・欠測(#)は NaN
    return out
