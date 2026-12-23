"""藤部 (1992) の海からの風 + 前線形成関数の線で選んだ事例(kanto_fujibe_event_list.py)のビューアを、採用中のビューア(2_kanto_front/viewer)の画面をもとに作る(試し)。
  data: 249事例の毎時のコマ(番号 2001〜)と、今の一覧から消える事例(今の番号のまま。採用中のビューアのファイルを写す)
  page: index.html(文言・分類・銚子と館山の海からの風の表示を差し替える)
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> <hourly.pkl> <stations.csv> <fujibe の data> <採用中の viewer> <出力>
次に make_viewer_add_slp.py(番号 2001〜)、pack_viewer.py"""
import sys, json, os, re, shutil
from multiprocessing import Pool
import numpy as np, pandas as pd
import make_viewer_data as MV
from kanto_profile_runs import threshold


def page(V, O, n):
    s = open(f'{V}/index.html', encoding='utf-8').read()
    def rep(a, b, k=1):
        nonlocal s; assert s.count(a) == k, (s.count(a), a[:60]); s = s.replace(a, b)
    def cut(pat, b):
        nonlocal s; s, k = re.subn(pat, lambda m: b, s, flags=re.S); assert k == 1, (k, pat[:60])
    rep('<title>関東の局地前線 事例ビューア</title>', '<title>関東の局地前線 事例ビューア(試行: 藤部さんの条件)</title>'); rep('<h1>関東の局地前線 事例ビューア</h1>', '<h1>関東の局地前線 事例ビューア(試行: 藤部さんの条件)</h1>')
    cut(r'<p>局地前線の275事例.*?</p>', f'<p>局地前線かどうかを藤部 (1992) の「海からの風」で決め、前線の位置を前線形成関数で引いた{n["all"]}事例(11〜3月、2009/10〜2024/25)を、事例の3時間前から3時間後まで、1時間ごとに再生します。色が気温、矢印が地点の風、黒線が前線ラインです。赤い三角は風の条件を見る銚子と館山で、塗りつぶしはその時刻に条件を満たすことを表します。オレンジの四角はウィンドプロファイラの地点で、地図の下に上空の風を表示します。</p>')
    cut(r'<select id="cls".*?</select>', f'<select id="cls" aria-label="分類で絞り込む"><optgroup label="藤部さんの条件の事例({n["all"]}事例)"><option value="all">すべて</option><option value="new">新しく加わる({n["new"]}事例)</option><option value="same">今の275事例と重なる({n["same"]}事例)</option><option value="bad">前に外した事例と重なる({n["bad"]}事例)</option></optgroup><optgroup label="比べる"><option value="lost">今の275事例から消える({n["lost"]}事例)</option></optgroup></select>')
    rep('<dt>前線ライン</dt>', '<dt>海からの風</dt><dd id="o-sea">—</dd>\n<dt>前線ライン</dt>'); rep('placeholder="例 177"', 'placeholder="例 2001"')
    cut(r"const CLS = \{.*?\n", "const CLS = {new:'新しく加わる', same:'今の一覧と重なる', bad:'前に外した事例と重なる', lost:'今の一覧から消える'};\n"); cut(r'const FRONT = .*?\n', '')
    cut(r'const groupOf = .*?\n', """const groupOf = e => e.cls === 'lost' ? 'lost' : 'all';
// 藤部 (1992・1990) の海からの風: 銚子 北北東〜南西、館山 東〜西南西、どちらも 5 m/s 以上(風向は16方位を整数の度にしたもの)
const D16 = ['北','北北東','北東','東北東','東','東南東','南東','南南東','南','南南西','南西','西南西','西','西北西','北西','北北西'], SEA = {'銚子':[22, 225], '館山':[90, 248]};
const sea = f => Object.entries(SEA).map(([n, [a, b]]) => { const k = M.st.findIndex(s => s.n === n), ws = f.ws[k], wd = f.wd[k]; return {n, k, ws, wd, ok: ws != null && wd != null && ws >= 50 && wd >= a && wd <= b}; });
""")
    rep('  // ウィンドプロファイラの地点\n', """  for (const q of sea(f)) {
    const s = M.st[q.k], [x, y] = P(s.lon, s.lat), r = 9 * d;
    cx.beginPath(); cx.moveTo(x, y - r); cx.lineTo(x + r * .9, y + r * .7); cx.lineTo(x - r * .9, y + r * .7); cx.closePath();
    cx.lineWidth = 5 * d; cx.strokeStyle = '#fff'; cx.stroke(); cx.fillStyle = q.ok ? '#c8102e' : '#fff'; cx.fill(); cx.lineWidth = 2.2 * d; cx.strokeStyle = '#c8102e'; cx.stroke();
    cx.font = `600 ${13 * d}px Geist, sans-serif`; cx.lineWidth = 3 * d; cx.strokeStyle = 'rgba(255,255,255,.95)';
    cx.textAlign = 'right'; cx.strokeText(q.n, x - 11 * d, y + 14 * d); cx.fillStyle = '#111'; cx.fillText(q.n, x - 11 * d, y + 14 * d); cx.textAlign = 'left';
  }
  // ウィンドプロファイラの地点
""")
    cut(r"  \$\('o-c'\)\.textContent = .*?\n", """  $('o-c').textContent = `${CLS[e.cls]}${e.now ? `(今の No.${e.now.join('・')})` : ''}${e.act != null ? `(動きの大きさ ${e.act} km/h)` : ''}${e.why ? `(${e.why})` : ''}${e.lab ? `(判定: ${e.lab})` : ''}${e.cad ? `(CAD の期間 ${e.cadp} と重なる)` : ''}`;
  $('o-sea').textContent = sea(f).map(q => `${q.n} ${q.ws == null ? '欠測' : q.ws === 0 ? '静穏' : `${q.wd == null ? '' : D16[Math.round(q.wd / 22.5) % 16]} ${(q.ws / 10).toFixed(1)} m/s`}${q.ok ? '(満たす)' : ''}`).join('、');
""")
    cut(r"  \$\('setnote'\)\.textContent = .*?\n", "  $('setnote').textContent = e.cls === 'lost' ? NOTE_LOST : $('cls').value === 'new' ? NOTE_NEW : $('cls').value === 'bad' ? NOTE_BAD : NOTE;\n")
    cut(r"    const fr = FRONT\.has\(e\.cls\);\n.*?continue;\n", "    if (c === 'all' ? e.cls === 'lost' : e.cls !== c) continue;\n")
    cut(r"    o\.textContent = `.*?\n", "    o.textContent = `${e.start.slice(0, 10)} ${e.start.slice(11, 13)}時〜 No.${e.id} ${e.dur}時間 ${CLS[e.cls]}${e.now ? ` No.${e.now.join('・')}` : ''}${e.cad ? ' ・CAD' : ''}${e.wp ? '' : ' ・上空の風なし'}`;\n")
    rep("$('cls').value = e ? groupOf(e) : 'front'", "$('cls').value = e ? groupOf(e) : 'all'"); rep("$('cls').value = 'front'; $('setnote')", "$('cls').value = 'all'; $('setnote')")
    cut(r"const NOTE = '.*?(?=async function loadList)", f"""const NOTE = '条件: ①海からの風がある(銚子が東北東〜南西で5 m/s以上、または館山が東〜西南西で5 m/s以上。藤部 1992 の値)②前線形成関数の線が50 km以上引ける(引き方は今の条件と同じ)③ ①と②が6時間以上続く(1時間の切れ目はつなぐ)④総観規模の前線の形(熊谷の寒気の層が厚く、風向が上空へ向かって反時計回りに30°以上回る。CAD型は除く)ではない。熊谷の地上風・上空の南風、館山の2 m/s以上、上空の観測の抜けの条件は使っていない。';
const NOTE_NEW = '新しく加わる{n["new"]}事例: 今の条件では見つかっていなかった事例。まだ天気図や目で確認していないので、総観規模の前線が混ざっている可能性がある。';
const NOTE_BAD = '前に外した事例と重なる{n["bad"]}事例: 総観規模の前線などと判定して、今の一覧から外した事例が、この条件でまた入ったもの。理由は「事例の分類」に書いてある。';
const NOTE_LOST = '今の275事例のうち、藤部さんの条件では見つからない{n["lost"]}事例。番号は今のビューアと同じ。';
""")
    open(f'{O}/index.html', 'w', encoding='utf-8').write(s)


if __name__ == '__main__':
    PK, SC, D, V, O = sys.argv[1:6]; os.makedirs(O, exist_ok=True); one = pd.Timedelta('1h'); E = pd.read_csv(f'{D}/fujibe_events.csv', parse_dates=['start', 'end']).fillna(''); L = pd.read_csv(f'{D}/fujibe_lost.csv'); M = json.load(open(f'{V}/events.json')); old = {e['id']: e for e in M['events']}; THR = threshold(D)
    C = pd.read_csv(f'{D}/cad_ohara_events.csv'); C = C.assign(start=pd.to_datetime(C.start, format='%Y-%m-%d %H'), end=pd.to_datetime(C.end, format='%Y-%m-%d %H')); Q = pd.read_csv(f'{D}/speed_events.csv').set_index('event').activity; sh = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); sh = sh[sh.speed.notna()].sort_values(['event', 't']); sh['v3'] = sh.groupby('event').speed.transform(lambda x: x.rolling(3, center=True, min_periods=2).mean()); sp = {(e, t): round(float(v), 1) for e, t, v in zip(sh.event, sh.t, sh.v3)}
    J = []; H = []
    for r in E.itertuples():
        c = C[(C.start <= r.end) & (C.end >= r.start)]; e = dict(id=int(r.event), start=f'{r.start:%Y-%m-%d %H:%M}', end=f'{r.end:%Y-%m-%d %H:%M}', dur=int((r.end - r.start) / one) + 1, cls={'新しい': 'new', '今と重なる': 'same', '前に外した': 'bad'}[r.kind], act=round(float(Q[r.event]), 1) if r.event in Q.index else None)
        if r.now: e['now'] = [int(x) for x in str(r.now).split(';')]
        for k, w in (('why', r.why), ('lab', r.label)):
            if w: e[k] = w
        if len(c): e.update(cad=True, cadp='、'.join(f'{q.start:%m/%d %H}時〜{q.end:%m/%d %H}時' for q in c.itertuples()))
        J.append(e); H.append(pd.date_range(r.start - MV.PAD * one, r.end + MV.PAD * one, freq='h'))
    allh = sorted({t for x in H for t in x}); print('事例', len(J), '時刻', len(allh), flush=True)
    with Pool(4, initializer=MV.init, initargs=(PK, SC, THR, THR)) as p: fr = dict(zip(allh, p.map(MV.frame, allh, chunksize=8)))
    WP = MV.load_wp(D, allh); wu, wv = WP.u.to_dict(), WP.v.to_dict(); idx = {s['n']: i for i, s in enumerate(M['st'])}
    for e, r, hrs in zip(J, E.itertuples(), H):
        fs = [dict(fr[t], **{k: [x for x in fr[t][k] if x['ty']] for k in ('lines', 'iso')}, v=sp.get((e['id'], t)), **{'in': int(r.start <= t <= r.end)}) for t in hrs]; prof = {}
        for code, jp in MV.WPST:
            g = lambda w: [[int(round(w[(code, z, t)] * 10)) if (code, z, t) in w else None for z in MV.WPH] for t in hrs]; a, b = g(wu), g(wv)
            if any(x is not None for row in a for x in row): prof[jp] = dict(k=idx[jp], u=a, v=b)
        json.dump(MV.clean(dict(id=e['id'], frames=fs, prof=prof or None, ph=MV.WPH)), open(f'{O}/ev_{e["id"]}.json', 'w'), separators=(',', ':'), allow_nan=False); e['wp'] = int(bool(prof))
    for i in L.event:
        q = {k: old[i][k] for k in ('id', 'start', 'end', 'dur', 'act', 'cad', 'cadp', 'wp') if k in old[i]}; w = L.label[L.event == i].iloc[0]; J.append(dict(q, cls='lost', **({'lab': w} if isinstance(w, str) else {}))); shutil.copy(f'{V}/ev_{i}.json', O)
    M['events'] = J; json.dump(MV.clean(M), open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); [shutil.copy(f'{V}/{x}', O) for x in ('map.jpg', 'map_relief.jpg')]
    k = pd.Series([e['cls'] for e in J]).value_counts(); page(V, O, dict(all=len(E), **k.to_dict())); print(k.to_dict(), 'CAD', sum(bool(e.get('cad')) for e in J if e['cls'] != 'lost'))
