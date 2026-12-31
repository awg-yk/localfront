"""藤部 (1992) の方法で見つけた候補(kanto_fujibe.py の449候補)を、今の引き方の線と見比べるビューアを作る(2026-12-31、ユーザー)。画面は viewer/index.html から作る(作り直すときもこのスクリプトを動かす)。
事例の番号は候補の古い順(同じ時刻なら暖気が先)の 1〜449。画面では F1〜F449 と書く(今の事例の番号とは別)。
events.json の cls: ws = 暖気の前線・海からの風(通過の直後の風が90〜240°)、wn = 暖気の前線・北西の風、wo = 暖気の前線・その他、co = 寒気の前線。near = 通過した地点のうち、線から20 km以内の割合(%)、fr = 重なる今の事例の番号。
ev_<No>.json の各時刻の fj = [[地点の番号, 気温の変化(平均からの差)×10, その時刻か1時間前の線までの近いほうの距離 km(線がなければ null)], …](その時刻までの1時間に、候補と同じ向きの通過があった地点)。
使い方: python3 make_viewer_fujibe.py <hourly.pkl> <stations.csv> <data> <今の viewer> <出力フォルダ>  (次に make_viewer_add_slp / adv / charts / aeros / pair / pack_viewer を出力フォルダに対して動かす)"""
import sys, json, os, re, shutil
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import kanto_grid as K, make_viewer_data as MV
from make_viewer_events import write
from kanto_profile_runs import threshold


def page(s, n):
    """今のビューアの画面を、藤部の候補用に直す。n = 分類ごとの数"""
    def r(a, b, c=1):
        nonlocal s; assert s.count(a) == c, (s.count(a), a[:60]); s = s.replace(a, b)

    def cut(a, b, new):
        nonlocal s; i = s.index(a); assert s.count(a) == 1, a[:60]; j = s.index(b, i); s = s[:i] + new + s[j:]
    NN = re.search(r'局地前線の(\d+)事例', s)[1]
    r('<title>関東の局地前線 事例ビューア</title>', '<title>藤部さんの方法の前線候補ビューア</title>'); cut('<meta name="claude:search"', '\n', '<meta name="claude:search" content="藤部 (1992) の方法で前線の通過と判定した地点と、不連続線の引き方を、関東平野の地図の上で1時間ごとに見比べるビューア。">')
    r('<h1>関東の局地前線 事例ビューア</h1>', '<h1>藤部さんの方法と、今の線の引き方の見比べ</h1>')
    cut('<p>局地前線の', '\n', f'<p>藤部 (1992) の条件で見つけた{n["all"]}候補(11〜3月、2009/10〜2024/25)です。<b>丸 = 藤部さんの方法で前線が通過した地点</b>(塗りつぶし = この1時間に通過、輪 = それより前に通過。赤 = 気温が上がる、青 = 下がる)、<b>黒い線 = 今の引き方の不連続線</b>(点線 = 今の条件を満たさない)、灰色の線 = 1時間前の線。通過は1時間前から今までの間に起きるので、丸が灰色と黒の線の間か、その近くにあれば位置が合っています。</p>')
    o = lambda k, t: f'<option value="{k}">{t}({n[k]}候補)</option>'
    cut('<select id="cls"', '\n', '<select id="cls" aria-label="分類で絞り込む"><optgroup label="暖気の前線・海からの風(南東〜南西)">' + o('ws', 'すべて') + o('ok', '線と位置が合う') + o('ng', '線と位置がずれる') + o('in', '今の@@事例に入っている') + o('no', '今の@@事例に入っていない') + '</optgroup><optgroup label="ほかの前線">' + o('wn', '暖気の前線・北西の風') + o('wo', '暖気の前線・その他の風') + o('co', '寒気の前線') + '</optgroup><optgroup label="全部">' + o('all', 'すべての候補') + '</optgroup></select>')
    r('placeholder="例 177"', 'placeholder="例 17"')
    cut("const CLS = {", '\n', "const CLS = {ws:'暖気の前線・海からの風', wn:'暖気の前線・北西の風', wo:'暖気の前線・その他の風', co:'寒気の前線'};")
    cut("const FRONT = new Set(", '\n', "const HIT = {all:e => true, ok:e => e.cls === 'ws' && e.near >= 50, ng:e => e.cls === 'ws' && e.near < 50, in:e => e.cls === 'ws' && e.fr.length, no:e => e.cls === 'ws' && !e.fr.length};\n// 藤部 (1992) の風の流れ込み: [地点, 記号, 風向の範囲(時計回り。データの風向は小数を切り捨てた整数), 風速 m/s × 10]\nconst INF = [['銚子', 67, 225, 50], ['館山', 90, 247, 50], ['前橋', 247, 22, 30], ['水戸', 337, 112, 30]];\nconst flow = f => INF.map(([n, a, b, v]) => { const k = M.st.findIndex(s => s.n === n), ws = f.ws[k], wd = f.wd[k]; return {n, ws, wd, ok: ws != null && wd != null && ws >= v && (a < b ? wd >= a && wd <= b : wd >= a || wd <= b)}; });\nconst FC = () => M.events.find(x => x.id === cur.id).sg > 0 ? '#d01c1c' : '#1457c4';")
    cut('const groupOf = ', '\n', 'const groupOf = e => e.cls;')
    r('<dt id="d-v">前線の速度</dt><dd id="o-v">—</dd>', '<dt>この1時間に<br>通過した地点</dt><dd id="o-fj">—</dd>\n<dt>通過した時刻</dt><dd id="o-fh">—</dd>\n<dt>風の流れ込み<br>(藤部さんの条件)</dt><dd id="o-fl">—</dd>')
    r('海からの風<br>(5 m/s以上)', '海からの風<br>(今の条件)'); r('事例の期間</dt>', '候補の期間</dt>'); r('事例の分類</dt>', '候補の分類</dt>'); r('<h2>事例</h2>', '<h2>候補</h2>'); r('番号で開く', '番号で開く(F)'); r('この番号の事例はありません', 'この番号の候補はありません')
    r('<h2>表示</h2>', '<h2>表示</h2>\n<label><input type="checkbox" id="c-fj" checked> 藤部さんの方法で通過した地点(丸)</label>\n<label><input type="checkbox" id="c-g0" checked> 1時間前の線(灰色)</label>')
    r('id="c-p5" checked', 'id="c-p5"'); r('id="c-p6" checked', 'id="c-p6"'); r("['c-tc', ", "['c-fj', 'c-g0', 'c-tc', ")
    r('速度は前線に直角な向きの3時間平均で、冷たい側(北)へ進むと正です。', '')
    # 線: 1時間前の線 → 今の線 → 通過した地点
    r("  for (const L of f.lines) {\n    if (!$('c-g').checked) continue;", "  if ($('c-g0').checked && fi) for (const L of cur.frames[fi - 1].lines) for (const [c, w] of [['rgba(255,255,255,.85)', 6], ['#7d828a', 3.5]]) { cx.beginPath(); L.p.forEach(([lo, la], i) => { const [x, y] = P(lo, la); i ? cx.lineTo(x, y) : cx.moveTo(x, y); }); cx.setLineDash([]); cx.strokeStyle = c; cx.lineWidth = w * d; cx.stroke(); }\n  for (const L of f.lines) {\n    if (!$('c-g').checked) continue;")
    r("  // stations\n", "  if ($('c-fj').checked) drawFj(d);\n  // stations\n")
    r("  // ウィンドプロファイラの地点\n", "  if ($('c-fj').checked) drawFjT(d);\n  // ウィンドプロファイラの地点\n")
    r("    cx.strokeRect(x - 6 * d, y - 6 * d, 12 * d, 12 * d); cx.fillRect(x - 5 * d, y - 5 * d, 10 * d, 10 * d);", "    if (!($('c-fj').checked && cur.frames.slice(0, fi + 1).some(q => q.fj.some(v => v[0] === cur.prof[jp].k)))) { cx.strokeRect(x - 6 * d, y - 6 * d, 12 * d, 12 * d); cx.fillRect(x - 5 * d, y - 5 * d, 10 * d, 10 * d); }   // 通過の丸があるときは、四角を描かない")
    r("function draw() {", """// 藤部さんの方法で通過した地点。塗りつぶし = この1時間、輪 = それより前
function drawFj(d) {
  const c = FC(), now = new Set(cur.frames[fi].fj.map(q => q[0])), old = new Set(cur.frames.slice(0, fi).flatMap(f => f.fj.map(q => q[0])));
  for (const k of old) if (!now.has(k)) { const [x, y] = P(M.st[k].lon, M.st[k].lat); for (const [q, w] of [['rgba(255,255,255,.9)', 5], [c, 2.6]]) { cx.beginPath(); cx.arc(x, y, 7.5 * d, 0, 7); cx.strokeStyle = q; cx.lineWidth = w * d; cx.stroke(); } }
  for (const k of now) { const [x, y] = P(M.st[k].lon, M.st[k].lat); cx.beginPath(); cx.arc(x, y, 10 * d, 0, 7); cx.fillStyle = c; cx.fill(); cx.strokeStyle = '#fff'; cx.lineWidth = 2 * d; cx.stroke(); }
}
function drawFjT(d) {
  const c = FC(); cx.font = `700 ${14 * d}px Geist, sans-serif`; cx.textAlign = 'center'; cx.textBaseline = 'middle';
  for (const [k, v] of cur.frames[fi].fj) { const [x, y] = P(M.st[k].lon, M.st[k].lat), t = `${v > 0 ? '+' : '−'}${(Math.abs(v) / 10).toFixed(1)}`; cx.lineWidth = 4.5 * d; cx.strokeStyle = '#fff'; cx.strokeText(t, x, y + 20 * d); cx.fillStyle = c; cx.fillText(t, x, y + 20 * d); }
  cx.textAlign = 'start'; cx.textBaseline = 'alphabetic';
}
function draw() {""")
    r("b.textContent = f.in ? '事例中 ' : '前後 ';", "b.textContent = f.in ? '候補の期間 ' : '前後 ';")
    cut("  $('o-v').textContent", '\n', "  const DT = f0 => f0.fj.map(([k, v, km]) => `${M.st[k].n}(${v > 0 ? '+' : '−'}${(Math.abs(v) / 10).toFixed(1)} ℃、${km == null ? '線なし' : `線から${km} km`})`).join('、');\n  $('o-fj').textContent = f.fj.length ? DT(f) : 'なし';\n  $('o-fh').textContent = cur.frames.filter(q => q.fj.length).map(q => `${+q.t.slice(11, 13)}時 ${q.fj.length}地点`).join('、');\n  $('o-fl').textContent = flow(f).map(q => `${q.n} ${q.ws == null ? '欠測' : q.ws === 0 ? '静穏' : `${q.wd == null ? '' : D16[Math.round(q.wd / 22.5) % 16]} ${(q.ws / 10).toFixed(1)} m/s`}${q.ok ? '(満たす)' : ''}`).join('、');")
    cut("  $('o-c').textContent", '\n', "  $('o-c').textContent = `${CLS[e.cls]}。通過した地点 ${e.ns}、そのうち線から20 km以内 ${e.near}%${e.cls === 'ws' || e.near >= 50 ? (e.near >= 50 ? '(位置が合う)' : '(位置がずれる)') : ''}。${e.fr.length ? `今の事例 No.${e.fr.join('・')} と重なる` : '今の@@事例には入っていない'}`;")
    cut("  $('setnote').textContent = e.cls", '\n', "  $('setnote').textContent = NOTE;")
    cut("const NOTE = '", 'async function loadList()', "const NOTE = '藤部 (1992) の条件: 銚子(東北東〜南西 5 m/s以上)・館山(東〜西南西 5 m/s以上)・前橋(西南西〜北北東 3 m/s以上)・水戸(北北西〜東南東 3 m/s以上)のどれかを満たす時間に、1時間で気温(標高150 m未満の55地点の平均からの差)が1.5 ℃以上変わり、風向が90°以上変わるか風速が3 m/s以上強まり、変わった後の風向が流れ込みの風と45°以内の地点を「通過」とする。同じ向きの通過が8地点以上のものを候補にした。論文にある目視の確認と、移動する線として追えるかの確認はしていない。「位置が合う」= 通過した地点の半分以上が、その時刻か1時間前の線から20 km以内。番号は F1〜F449 で、今の事例ビューアの番号とは別。';\n")
    r("$('cls').value = 'front'; $('setnote')", "$('cls').value = 'ws'; $('setnote')")
    cut("    const fr = FRONT.has(e.cls);", '    const o = document', "    if (!(HIT[c] ? HIT[c](e) : e.cls === c)) continue;\n")
    cut("    o.textContent = `No.${e.id}", '\n', "    o.textContent = `F${e.id}  ${e.start.slice(0, 10)} ${e.start.slice(11, 13)}時〜 ${e.dur}時間 ・${e.ns}地点 ・${e.near}%${e.fr.length ? ` ・No.${e.fr.join('・')}` : ''}${c === 'all' ? ` ・${CLS[e.cls]}` : ''}`;")
    r('q.label += `(${q.children.length}事例)`', 'q.label += `(${q.children.length}候補)`'); r(".find(q => q.id === +$('no').value)", ".find(q => q.id === +$('no').value.replace(/\\D/g, ''))")
    r("const e = M.events.find(x => x.id === id); $('cls').value = e ? groupOf(e) : 'front'; fill();", "const e = M.events.find(x => x.id === id); $('cls').value = groupOf(e); fill();")
    r(': M.events[0].id;', ": M.events.find(e => e.cls === 'ws').id;"); r('前の事例</button>', '前の候補</button>'); r('次の事例</button>', '次の候補</button>'); r("'事例の期間中'", "'候補の期間中'"); r('オレンジの帯が事例の期間です', 'オレンジの帯が候補の期間です'); r('<h2>天気図(事例の前後)', '<h2>天気図(候補の前後)'); return s.replace('@@', NN)


if __name__ == '__main__':
    PK, SC, D, V, O = sys.argv[1:6]; os.makedirs(O, exist_ok=True); THR = threshold(D); MV.PICK.update(MV.FL.picks(D)); one = pd.Timedelta('1h')
    C = pd.read_csv(f'{D}/fujibe_line_check.csv', parse_dates=['start', 'end']).sort_values(['start', 'sign'], ascending=[True, False]).reset_index(drop=True); Q = pd.read_csv(f'{D}/fujibe_passages.csv', parse_dates=['t'])
    cls = C.type.map(lambda s: 'co' if s[0] == '寒' else 'ws' if 'WsE' in s or 'Wsw' in s else 'wn' if 'WNw' in s else 'wo')
    J = [dict(id=i + 1, start=r.start, end=r.end, cls=c, sg=int(r.sign), ns=int(r.n_stn), near=0, fr=[int(x) for x in str(r.event).split('・')] if isinstance(r.event, str) else [int(r.event)] if r.event == r.event else []) for i, (r, c) in enumerate(zip(C.itertuples(), cls))]
    M = json.load(open(f'{V}/events.json')); M.pop('pack', None); write(J, M, {}, THR, PK, SC, D, O); ix = {s['n']: k for k, s in enumerate(M['st'])}; XY = np.array([((s['lon'] - 140) * K.KX, (s['lat'] - 36) * K.KY) for s in M['st']]); bad = nof = 0
    for e, r in zip(J, C.itertuples()):
        p = f'{O}/ev_{e["id"]}.json'; d = json.load(open(p)); q = Q[(Q.sign == r.sign) & (Q.t >= r.start) & (Q.t <= r.end)]; km = [cKDTree(np.array([((a - 140) * K.KX, (b - 36) * K.KY) for a, b in f['lines'][0]['p']])).query(XY)[0] if f['lines'] else np.full(len(XY), np.inf) for f in d['frames']]; m = []
        for i, f in enumerate(d['frames']):
            f['fj'] = []
            for x in q[q.t == pd.Timestamp(f['t'])].itertuples(): k = ix[x.station]; v = min(km[i][k], km[i - 1][k]); m.append(v); f['fj'].append([k, int(round(x.dT * 10)), int(round(v)) if np.isfinite(v) else None])
        assert len(m) == len(q); e['near'] = int(round(100 * np.mean(np.array(m) <= 20))); bad += abs(np.mean(np.array(m) <= 20) - r.near) > .011
        if e['cls'] == 'ws' and (r.near >= .5) != (e['near'] >= 50): print('境目がずれる', e['id'], r.near, e['near'])
        json.dump(d, open(p, 'w'), separators=(',', ':'), allow_nan=False)
    M['events'] = J; json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); w = [e for e in J if e['cls'] == 'ws']
    n = dict(all=len(J), ok=sum(e['near'] >= 50 for e in w), ng=sum(e['near'] < 50 for e in w), no=sum(not e['fr'] for e in w), **{k: sum(e['cls'] == k for e in J) for k in ('ws', 'wn', 'wo', 'co')}); n['in'] = len(w) - n['no']
    open(f'{O}/index.html', 'w').write(page(open(f'{V}/index.html').read(), n)); shutil.copy(f'{V}/map_relief.jpg', O); print(n, '線との距離の割合が表と違う', bad)
