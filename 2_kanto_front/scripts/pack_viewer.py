"""ビューアを claude.ai に反映するための形にする: 事例のファイル(ev_*.json)を一覧の順に6事例ずつ pk_<番号>.json にまとめ(格子の気温 g は、大きさを減らすため、隣の値との差 gd にする。index.html の読み込みで戻す)、events.json に pack(事例の番号 → pk の番号)を加える。
天気図(make_viewer_charts.py の ch_<No>.webp)も、同じ番号の ct_<番号>.json に文字にして(base64)まとめる。
事例のファイルも gzip で圧縮して {"z": base64} の形にする(2026-12-29 から。index.html の unz で戻す)。比べる用の線(make_viewer_ends.py の ends.json、make_viewer_level.py の level.json)も同じ。
監視局(make_viewer_aeros.py の aq_<No>.json)も、同じ番号の aq_<番号>.json にまとめる。1ページの上限(256 MiB)に収めるため、gzip で圧縮して {"z": base64} の形にする(index.html の unz で戻す)。
注意: viewer/events.json には pack がない。出力フォルダへ手で上書きすると、画面が「事例のデータを読み込めませんでした」になる(2026-12-28 に起きた)。一覧を直したら、必ずこのスクリプトを動かし直す。
使い方: python3 pack_viewer.py <viewer> <出力フォルダ> [ch_*.webp のフォルダ] [aq_*.json のフォルダ]"""
import sys, json, os, shutil, glob, base64, gzip
V, O = sys.argv[1:3]; C = sys.argv[3] if len(sys.argv) > 3 else None; Q = sys.argv[4] if len(sys.argv) > 4 else None; os.makedirs(O, exist_ok=True); [os.remove(p) for p in glob.glob(f'{O}/pk_*.json') + glob.glob(f'{O}/ct_*.json') + glob.glob(f'{O}/aq_*.json')]
M = json.load(open(f'{V}/events.json')); ids = [e['id'] for e in M['events']]; M['pack'] = {i: k // 6 for k, i in enumerate(ids)}
def small(i):
    d = json.load(open(f'{V}/ev_{i}.json'))
    for f in d['frames']:
        p, o = 0, []
        for v in f.pop('g'): o.append(None if v is None else v - p); p = p if v is None else v
        f['gd'] = o
    return d


def gz(q): return {'z': base64.b64encode(gzip.compress(q, 9, mtime=0)).decode()}


for k in range(0, len(ids), 6): json.dump(gz(json.dumps([small(i) for i in ids[k:k + 6]], separators=(',', ':')).encode()), open(f'{O}/pk_{k // 6}.json', 'w'))
for k in range(0, len(ids), 6) if C else ():
    q = {i: 'data:image/webp;base64,' + base64.b64encode(open(f'{C}/ch_{i}.webp', 'rb').read()).decode() for i in ids[k:k + 6] if os.path.exists(f'{C}/ch_{i}.webp')}
    if q: json.dump(q, open(f'{O}/ct_{k // 6}.json', 'w'), separators=(',', ':'))
for k in range(0, len(ids), 6) if Q else ():
    q = {i: json.load(open(f'{Q}/aq_{i}.json')) for i in ids[k:k + 6] if os.path.exists(f'{Q}/aq_{i}.json')}
    if q: json.dump({'z': base64.b64encode(gzip.compress(json.dumps(q, ensure_ascii=False, separators=(',', ':')).encode(), 9, mtime=0)).decode()}, open(f'{O}/aq_{k // 6}.json', 'w'))
json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); [shutil.copy(f'{V}/{f}', O) for f in ('index.html', 'map_relief.jpg', 'charts.json', 'adv.json', 'pair.json')]; [json.dump(gz(open(f'{V}/{f}', 'rb').read()), open(f'{O}/{f}', 'w')) for f in ('ends.json', 'level.json')]
print(len(ids), '事例', len(glob.glob(f'{O}/pk_*.json')), 'ファイル', round(sum(os.path.getsize(p) for p in glob.glob(f'{O}/*')) / 1e6, 1), 'MB')
