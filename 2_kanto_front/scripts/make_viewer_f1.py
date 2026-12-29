"""比べる用(採用していない。2026-12-29、ユーザーの希望): 2026-12-23〜28 に使っていた、前線形成関数 1 ℃/100 km/時以上の引き方の線を、ビューアに緑で重ねる。
当時の引き方(kanto_front_line.band_lines): 前線形成関数の帯の真ん中の気温 T*(場所ごとに変わる)の線のうち、前線形成関数 1 ℃/100 km/時以上、温度傾度 上位20%(13.0 ℃/100 km)以上の部分が 50 km 以上続くところ(途切れ20 km まで可)。1時刻に何本でも。±10 km の寄せはしない。
画面に描く時刻(ev_<No>.json の frames)すべて。事例の判定・速さには使わない。
出力: <viewer>/f1.json = {No: [その時刻の線のリスト [[[経度×1000, 緯度×1000], …], …](なければ 0), …(frames と同じ順)]}
使い方: python3 make_viewer_f1.py <hourly.pkl> <地点.csv> <data> <viewer>"""
import sys, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
import kanto_grid as K, kanto_front_line as FL
from kanto_common import load_stations
F1, THR = 1.0, 13.0     # 当時の値: 前線形成関数の下限(℃/100 km/時) / 温度傾度の下限(上位20%、℃/100 km)


def one(t):
    G = [K.interp(xy, D.loc[t].values.astype(float), mask) for D in (AT, AV, AU)]; o = []
    for m in FL.band_lines(*G, THR): q = m['xy'][np.unique(np.r_[0:len(m['xy']):2, len(m['xy']) - 1])]; o.append(np.c_[np.round((q[:, 0] / K.KX + 140) * 1000), np.round((q[:, 1] / K.KY + 36) * 1000)].astype(int).tolist())
    return t, o


if __name__ == '__main__':
    FL.FMIN = F1; HP, SPT, D, VW = sys.argv[1:5]; ids = [e['id'] for e in json.load(open(f'{VW}/events.json'))['events']]; F = {i: [(pd.Timestamp(f['t']), any(l['ok'] for l in f['lines'])) for f in json.load(open(f'{VW}/ev_{i}.json'))['frames']] for i in ids}
    P = pickle.load(open(HP, 'rb')); S = load_stations(SPT); N = [n for n in S if n in P]; xy = K.station_xy(S, N); mask = K.make_mask(xy)
    g = lambda c: pd.DataFrame({n: P[n][~P[n].index.duplicated()][c]['2009-10-31':'2025-04-02'] for n in N}); AT, ws, wd = g('temp'), g('ws'), np.radians(g('wd')); del P; AV, AU = ((-ws * fn(wd)).mask(ws == 0, 0.0) for fn in (np.cos, np.sin))
    H = sorted({t for v in F.values() for t, _ in v if t in AT.index})
    with Pool(4) as p: R = dict(p.imap(one, H, chunksize=20))
    json.dump({i: [R.get(t) or 0 for t, _ in v] for i, v in F.items()}, open(f'{VW}/f1.json', 'w'), separators=(',', ':')); on = [t for v in F.values() for t, ok in v if ok]; n = np.array([len(R[t]) for t in on]); print('画面の時刻', len(H), ' 今の線がある時刻', len(on), 'のうち緑も引ける', f'{(n > 0).mean():.0%}', '2本以上', f'{(n > 1).mean():.0%}')
