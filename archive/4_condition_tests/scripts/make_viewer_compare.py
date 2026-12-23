"""今の条件と藤部さんの条件を1つの画面で見比べるビューア(試し)。make_viewer_fujibe.py のビューアに、時刻ごとの条件の○×の表と、両方の期間を加える。
  data: 両方で見つかる事例のコマを、両方の期間を合わせた長さに作り直す(ほかの事例は写す)。毎時のコマに cp = [線, 熊谷の地上, 熊谷の上空, 館山2, 今の期間, 銚子5, 館山5, 藤部の期間](1/0、観測なしは null)
  add: 等圧線(make_viewer_add_slp.py)のあとに cp と in(どちらかの期間)を書き、index.html を作る
使い方(2_kanto_front/scripts で): PYTHONPATH=. python3 <このファイル> data|add <hourly.pkl> <stations.csv> <藤部の data> <今の data> <藤部のビューア> <kanto_compare_fujibe.py の出力> <出力>"""
import sys, json, os, re, shutil, glob
from multiprocessing import Pool
import pandas as pd
import make_viewer_data as MV
from kanto_profile_runs import threshold


def speeds(D):
    s = pd.read_csv(f'{D}/speed_hourly.csv', parse_dates=['t']); s = s[s.speed.notna()].sort_values(['event', 't']); s['v3'] = s.groupby('event').speed.transform(lambda x: x.rolling(3, center=True, min_periods=2).mean()); s = s.dropna(subset=['v3']); return {(e, t): round(float(v), 1) for e, t, v in zip(s.event, s.t, s.v3)}


def page(P, k):
    s = open(P, encoding='utf-8').read(); n = sum(k.values()); T = '関東の局地前線 事例ビューア(今の条件と藤部さんの条件の比較)'
    def rep(a, b, c=1):
        nonlocal s; assert s.count(a) == c, (s.count(a), a[:60]); s = s.replace(a, b)
    def cut(pat, b):
        nonlocal s; s, c = re.subn(pat, lambda m: b, s, flags=re.S); assert c == 1, (c, pat[:60])
    rep('関東の局地前線 事例ビューア(試行: 藤部さんの条件)', T, 2)
    cut(r'<p>局地前線かどうかを藤部 \(1992\).*?</p>', f'<p>今の条件(275事例)と、藤部さんの海からの風を使う条件(316事例)を見比べます。藤部さんの条件は、1992年の論文の風(銚子が東北東〜南西、または館山が東〜西南西)に、1990年の論文の北東の風(銚子が北北東〜東北東)を足したもので、どれも5 m/s以上です。前線の線の引き方は同じで、違うのは「どの時刻を局地前線とみなすか」です。地図の上の表に、時刻ごとにどの条件を満たしているかが出ます。色が気温、矢印が地点の風、黒線が前線ラインです。赤い三角は藤部さんの条件で風を見る銚子と館山で、塗りつぶしは満たしている時刻です。オレンジの四角はウィンドプロファイラの地点です。</p>')
    cut(r'<select id="cls".*?</select>', f'<select id="cls" aria-label="分類で絞り込む"><option value="all">すべて({n}事例)</option><option value="same">両方で見つかる({k["same"]}事例)</option><option value="lost">今の条件だけ({k["lost"]}事例)</option><option value="new">藤部さんの条件だけ({k["new"]}事例)</option><option value="bad">藤部さんの条件だけ・前に判定で外した({k["bad"]}事例)</option></select>')
    cut(r"const CLS = \{.*?\n", "const CLS = {new:'藤部さんだけ', same:'両方', bad:'藤部さんだけ・前に外した', lost:'今の条件だけ'};\n"); cut(r"const groupOf = .*?\n", "const groupOf = e => 'all';\n")
    rep("    if (c === 'all' ? e.cls === 'lost' : e.cls !== c) continue;\n", "    if (c !== 'all' && e.cls !== c) continue;\n")
    cut(r"    o\.textContent = `.*?\n", "    o.textContent = `${e.start.slice(0, 10)} ${e.start.slice(11, 13)}時〜 No.${e.id} ${CLS[e.cls]}${e.now ? ` 今のNo.${e.now.join('・')}` : ''}${e.wy ? ` ・${e.wy}` : ''}${e.cad ? ' ・CAD' : ''}`;\n")
    rep("${e.act != null ? `(動きの大きさ ${e.act} km/h)` : ''}${e.why ?", "${e.wy ? `。${e.cls === 'lost' ? '藤部さんの条件' : '今の条件'}に入らない理由: ${e.wy}` : ''}${e.why ?")
    cut(r"  \$\('o-in'\)\.textContent = .*?\n", "  $('o-in').textContent = f.cp[4] && f.cp[7] ? '両方の期間中' : f.cp[4] ? '今の条件だけ期間中' : f.cp[7] ? '藤部さんの条件だけ期間中' : '期間外';\n")
    cut(r"  \$\('setnote'\)\.textContent = .*?\n", "  $('setnote').textContent = NOTES[e.cls];\n")
    cut(r"const NOTE = '.*?(?=async function loadList)", """const NOTES = {
  same: '両方の条件で見つかる事例。始まりと終わりの時刻は、条件が違うので少しずれる。地図の上の表で比べられる。番号は藤部さんの条件の番号で、今のビューアの番号も並べてある。',
  lost: '今の条件だけで見つかる事例。藤部さんの条件では、銚子か館山の海からの風が5 m/s以上でないため入らないものがほとんど。番号は今のビューアと同じ。',
  new: '藤部さんの条件だけで見つかる事例。まだ天気図や目で確認していないので、総観規模の前線が混ざっている可能性がある。',
  bad: '藤部さんの条件だけで見つかるが、前に天気図などを見て、総観規模の前線などと判定して外した事例。'};
""")
    rep("$('setnote').textContent = NOTE;", "$('setnote').textContent = '';") if "$('setnote').textContent = NOTE;" in s else None
    rep('<p class="note">オレンジの帯が事例の期間です。', '<p class="note">オレンジの帯が、どちらかの条件の期間です。')
    i = s.index('<main>\n<div>\n') + 13
    s = s[:i] + """
<section style="margin-bottom:16px">
<h2>時刻ごとの条件(○ = 満たす、× = 満たさない、・ = 観測なし)</h2>
<canvas id="cmp" style="display:block;width:100%;cursor:pointer" role="img" aria-label="時刻ごとに、今の条件と藤部さんの条件を満たしているかの表"></canvas>
<p class="note">今の条件は、線・熊谷の地上・熊谷の上空がすべて○の時刻が6時間以上続くこと(館山は南の型だけ、期間の半分以上で○)。藤部さんの条件は、線が○で、銚子か館山のどちらかが○の時刻が6時間以上続くこと。どちらも1時間の切れ目はつなぐ。期間は太い帯で示す。クリックでその時刻へ移動。</p>
</section>
""" + s[i:]
    rep('function drawProf() {\n', """// 条件の表。cp = [線, 熊谷の地上, 熊谷の上空, 館山2, 今の期間, 銚子5, 館山5, 藤部の期間]
const CB = '#2a78d6', CO = '#eb6834';
const CMP = [[0, '前線の線(共通)', '#6b7078'], [1, '熊谷の地上: 海風なし', CB], [2, '熊谷の上空: 南風', CB], [3, '館山: 2 m/s以上', CB], [4, '今の条件の期間', CB, 1], [5, '銚子: 海風 5 m/s以上', CO], [6, '館山: 海風 5 m/s以上', CO], [7, '藤部さんの条件の期間', CO, 1]];
const cmpGeo = () => { const W = $('cmp').clientWidth || 600; return {W, L: W < 480 ? 128 : 158, n: cur.frames.length}; };
function drawCmp() {
  const c = $('cmp'), {W, L, n} = cmpGeo(), dpr = window.devicePixelRatio || 1, rh = 20, gap = 8, top = 4, y0 = i => top + i * rh + (i > 0 ? gap : 0) + (i > 4 ? gap : 0), H = y0(7) + rh + 20;
  c.width = W * dpr; c.height = H * dpr; c.style.height = H + 'px'; const g = c.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const cw = (W - L - 4) / n, css = getComputedStyle(document.body).color; g.textBaseline = 'middle';
  CMP.forEach(([k, lab, col, bar], r) => {
    const y = y0(r); g.fillStyle = css; g.font = `${bar ? 600 : 400} ${W < 480 ? 11 : 13}px Geist, "Hiragino Sans", "Noto Sans JP", sans-serif`; g.textAlign = 'left'; g.fillText(lab, 0, y + rh / 2, L - 6);
    cur.frames.forEach((f, i) => {
      const v = f.cp[k], x = L + i * cw;
      if (bar) { if (v) { g.fillStyle = col; g.fillRect(x, y + 3, cw + .5, rh - 6); } return; }
      g.globalAlpha = v ? .28 : .07; g.fillStyle = v ? col : css; g.fillRect(x + .5, y + .5, cw - 1, rh - 1); g.globalAlpha = 1;
      g.fillStyle = css; g.textAlign = 'center'; g.font = `${Math.min(13, cw + 2)}px sans-serif`; g.fillText(v == null ? '・' : v ? '○' : '×', x + cw / 2, y + rh / 2);
    });
  });
  g.font = '11px Geist, sans-serif'; g.textAlign = 'center'; g.fillStyle = css;
  cur.frames.forEach((f, i) => { const h = +f.t.slice(11, 13); if (h % 3 === 0) g.fillText(h + '時', L + (i + .5) * cw, H - 8); });
  g.strokeStyle = css; g.lineWidth = 2; g.strokeRect(L + fi * cw, top - 2, cw, H - 20 - top + 2);
}
$('cmp').addEventListener('click', ev => { if (!cur) return; const {L, W, n} = cmpGeo(), k = Math.floor((ev.clientX - $('cmp').getBoundingClientRect().left - L) / ((W - L - 4) / n)); if (k >= 0 && k < n) { stop(); fi = k; draw(); } });
function drawProf() {
  if (cur) drawCmp();
""")
    open(P, 'w', encoding='utf-8').write(s)


if __name__ == '__main__':
    mode, PK, SC, F, D, V, X, O = sys.argv[1:9]; one = pd.Timedelta('1h'); J = pd.read_csv(f'{X}/compare_events.csv').set_index('id'); M = json.load(open(f'{V}/events.json')); EV = {e['id']: e for e in M['events']}; [J.__setitem__(c, pd.to_datetime(J[c], format='ISO8601')) for c in ('a0', 'a1', 'b0', 'b1')]; span = dict(zip(J.index, zip(J[['a0', 'b0']].min(axis=1), J[['a1', 'b1']].max(axis=1)))); both = J.index[J.kind == '両方']
    if mode == 'data':
        shutil.copytree(V, O, dirs_exist_ok=True); THR = threshold(F); HR = {i: pd.date_range(span[i][0] - MV.PAD * one, span[i][1] + MV.PAD * one, freq='h') for i in both}; allh = sorted({t for x in HR.values() for t in x}); print('作り直す事例', len(both), '時刻', len(allh)); s1, s2 = speeds(F), speeds(D)
        with Pool(4, initializer=MV.init, initargs=(PK, SC, THR, THR)) as p: fr = dict(zip(allh, p.map(MV.frame, allh, chunksize=8)))
        WP = MV.load_wp(F, allh); wu, wv = WP.u.to_dict(), WP.v.to_dict(); idx = {s['n']: i for i, s in enumerate(M['st'])}
        for i, hrs in HR.items():
            v = lambda t: next((x for x in [s1.get((i, t))] + [s2.get((j, t)) for j in EV[i]['now']] if x is not None), None); prof = {}
            fs = [dict(fr[t], **{k: [x for x in fr[t][k] if x['ty']] for k in ('lines', 'iso')}, v=v(t)) for t in hrs]
            for code, jp in MV.WPST:
                g = lambda w: [[int(round(w[(code, z, t)] * 10)) if (code, z, t) in w else None for z in MV.WPH] for t in hrs]; a, b = g(wu), g(wv)
                if any(x is not None for row in a for x in row): prof[jp] = dict(k=idx[jp], u=a, v=b)
            json.dump(MV.clean(dict(id=int(i), frames=fs, prof=prof or None, ph=MV.WPH)), open(f'{O}/ev_{i}.json', 'w'), separators=(',', ':'), allow_nan=False)
    else:
        H = pd.read_csv(f'{X}/compare_hours.csv.gz', index_col=0, parse_dates=True); C = ['line', 'sfc', 'kum', 'tat2', 'now', 'cho5', 'tat5', 'fuj']; HH = {f'{t:%Y-%m-%d %H:%M}': [None if x != x else int(x) for x in r] for t, r in zip(H.index, H[C].astype(float).values)}
        for i, e in EV.items():
            d = json.load(open(f'{O}/ev_{i}.json')); a, b = span[i]
            for f in d['frames']: f['cp'] = [int(any(l['ty'] for l in f['lines']))] + HH.get(f['t'], [None] * 8)[1:]; f['in'] = int(a <= pd.Timestamp(f['t']) <= b)
            json.dump(d, open(f'{O}/ev_{i}.json', 'w'), separators=(',', ':'), allow_nan=False); e.update(start=f'{a:%Y-%m-%d %H:%M}', end=f'{b:%Y-%m-%d %H:%M}')
            if isinstance(J.why[i], str): e['wy'] = J.why[i]
        json.dump(M, open(f'{O}/events.json', 'w'), ensure_ascii=False, separators=(',', ':')); shutil.copy(f'{V}/index.html', O); k = pd.Series([e['cls'] for e in EV.values()]).value_counts().to_dict(); page(f'{O}/index.html', k); print(k)
