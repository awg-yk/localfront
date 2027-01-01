"""比較用のビューア(3条件の版)を作る: 以前の「①風・②気温差・③50 km以上の不連続線の3つが同時に6時間以上」で選んだ294事例の版(コミット c775215 から、②を50 km の広がりに変えた ce0fcca の前まで。まとめ済みのフォルダ)に、今の事例の番号と、今の条件で外れた理由を足す。論文の方法の CAD と、条件に当てはまらない事例は除く。
使い方: python3 make_viewer_three.py <294事例版のまとめ済みフォルダ> <今の viewer> <出力フォルダ>"""
import json, os, re, shutil, sys
O, V, D = sys.argv[1:4]; FR = {'stationary', 'middle', 'moving', 'none'}; os.makedirs(D, exist_ok=True)
M = json.load(open(f'{O}/events.json')); N = json.load(open(f'{V}/events.json'))['events']
M['events'] = [e for e in M['events'] if e['cls'] in FR or e['cls'] == 'ex']; ov = lambda a, L: [b for b in L if b['start'] <= a['end'] and b['end'] >= a['start']]
for e in M['events']:
    q = ov(e, N); e['cu'] = [b['id'] for b in q if b['cls'] in FR]; w = [b['ex'] for b in q if b.get('ex') and b['cls'] in ('ex', 'rm')]
    if not e['cu']: e['cw'] = w[0] if w else '条件を満たさない'
ids = {str(e['id']) for e in M['events']}; M['pack'] = {i: k for i, k in M['pack'].items() if i in ids}; fr = [e for e in M['events'] if e['cls'] in FR]; A, B, X, C = sum(bool(e['cu']) for e in fr), sum(not e['cu'] for e in fr), len(M['events']) - len(fr), sum(b['cls'] in FR for b in N)
for k in sorted(set(M['pack'].values())): [shutil.copy(f'{O}/{t}_{k}.json', D) for t in ('pk', 'ct', 'aq') if os.path.exists(f'{O}/{t}_{k}.json')]
[shutil.copy(f'{O}/{f}', D) for f in ('map_relief.jpg', 'charts.json', 'adv.json', 'pair.json')]; json.dump(M, open(f'{D}/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
s = open(f'{O}/index.html').read()
def r(a, b, rx=False):
    global s
    n = len(re.findall(a, s, re.S)) if rx else s.count(a); assert n == 1, (a[:60], n); s = re.sub(a, lambda m: b, s, flags=re.S) if rx else s.replace(a, b)
r('<title>関東の局地前線 事例ビューア</title>', '<title>局地前線 3条件の版(比較用)</title>')
r('<h1>関東の局地前線 事例ビューア</h1>', '<h1>局地前線 3条件の版(比較用)</h1>')
r('<p>局地前線の294事例(', f'<p>以前の条件で選んだ一覧です。①海からの風、②5 ℃以上の気温差、③50 km以上の不連続線の<b>3つが同時に6時間以上</b>続く事例で、今の条件(③の代わりに、気温と風が不連続な組が3組以上)とは別のものです。今の一覧は<a href="https://claude.ai/artifact/GWrRhS93oyYvMtPQeQrreL">関東の局地前線 事例ビューア</a>にあります。この一覧の294事例のうち、今の{C}事例にもあるのは{A}、ないのは{B}です。</p>\n<p>局地前線の294事例(')
r(r'<option value="nw">.*?</option>', f'', True); r('<optgroup label="局地前線に入れていないもの">', f'<optgroup label="今の{C}事例との比較"><option value="both">今の{C}事例にもある({A}事例)</option><option value="old">今の{C}事例にはない({B}事例)</option></optgroup><optgroup label="局地前線に入れていないもの">')
r(r'<option value="out">.*?</option><option value="cadoh">.*?</option>', f'<option value="out">外した事例({X}事例)</option>', True)
r("c === 'un' || c === 'nw' ? fr && e[c]", "c === 'both' ? fr && e.cu.length : c === 'old' ? fr && !e.cu.length : c === 'un' ? fr && e[c]")
r("${e.wp ? '' : ' ・上空の風なし'}`", "${FRONT.has(e.cls) ? e.cu.length ? ` ・今の No.${e.cu.join('・')}` : ' ・今はなし' : ''}${e.wp ? '' : ' ・上空の風なし'}`")
r("${e.cad ? `(CAD の期間 ${e.cadp} と重なる)` : ''}", "${e.cad ? `(CAD の期間 ${e.cadp} と重なる)` : ''}${FRONT.has(e.cls) ? e.cu.length ? `。今の一覧では No.${e.cu.join('・')}` : `。今の一覧にはない(${e.cw})` : ''}")
r(r"const NOTE_OUT = '.*?';", f"const NOTE_OUT = 'この版で、3つの条件は満たすが局地前線から外した{X}事例(総観規模の前線、局地前線ではないもの、寒冷前線が入る前が6時間未満のもの、寒冷前線が入った後のもの)。外した理由は一覧に書いてある。';", True)
r(r'<meta name="claude:search" content="[^"]*">', '<meta name="claude:search" content="関東平野の局地前線の事例を1時間ごとに再生する地図ビューアの、以前の条件の版。海からの風・5 ℃以上の気温差・50 km以上の不連続線の3つが同時に6時間以上続く294事例を、気温の分布、風の矢羽根、不連続線、天気図、上空の風で見る。今の一覧にある事例とない事例を絞り込んで見比べられる。">', True)
open(f'{D}/index.html', 'w').write(s); print(len(fr), X, '今にもある', A, 'ない', B, 'ファイル', len(os.listdir(D)))
