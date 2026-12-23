"""ビューアを claude.ai に反映するための形にする: 事例のファイル(ev_*.json)を一覧の順に6事例ずつ pk_<番号>.json にまとめ(格子の気温 g は、大きさを減らすため、隣の値との差 gd にする。index.html の読み込みで戻す)、events.json に pack(事例の番号 → pk の番号)を加える。
使い方: python3 pack_viewer.py <viewer> <出力フォルダ>"""
import sys, json, os, shutil, glob
V, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True); [os.remove(p) for p in glob.glob(f'{O}/pk_*.json')]
M = json.load(open(f'{V}/events.json')); ids = [e['id'] for e in M['events']]; M['pack'] = {i: k // 6 for k, i in enumerate(ids)}
def small(i):
    d = json.load(open(f'{V}/ev_{i}.json'))
    for f in d['frames']:
        p, o = 0, []
        for v in f.pop('g'): o.append(None if v is None else v - p); p = p if v is None else v
        f['gd'] = o
    return d


for k in range(0, len(ids), 6): json.dump([small(i) for i in ids[k:k + 6]], open(f'{O}/pk_{k // 6}.json', 'w'), separators=(',', ':'))
json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); [shutil.copy(f'{V}/{f}', O) for f in ('index.html', 'map.jpg', 'map_relief.jpg')]
print(len(ids), '事例', len(glob.glob(f'{O}/pk_*.json')), 'ファイル', round(sum(os.path.getsize(p) for p in glob.glob(f'{O}/*')) / 1e6, 1), 'MB')
