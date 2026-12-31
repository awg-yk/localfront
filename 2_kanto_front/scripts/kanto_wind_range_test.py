"""① の風向の範囲(館山 東〜西南西、銚子 北北東〜南西)を広げたときの事例の数(試し、2026-12-31、ユーザーの質問。このあと館山を西(270°)までにした)。ほかの条件(②③、6時間以上、④)は同じ。
検出(kanto_profile_runs → kanto_profile_events → kanto_event_select)を、範囲だけ変えて <作業>/<範囲>/ のデータの写しで動かす。もとのデータは変えない。
使い方: python3 kanto_tateyama_west_test.py <hourly.pkl> <stations.csv> <data> <候補.pkl(kanto_profile_runs.py の4つ目)> <作業フォルダ> <館山の西の端の度> [銚子の初めの度 銚子の終わりの度]  (北をまたぐときは初めを負の数にする。337.5° なら -22.5)"""
import sys, os, shutil, runpy
HP, SPT, D, CP, W, X = sys.argv[1:7]; C0, C1 = sys.argv[7:9] if len(sys.argv) > 8 else ('22.5', '225'); O = f'{W}/' + '_'.join(sys.argv[6:]); os.makedirs(O, exist_ok=True)
for f in os.listdir(D):
    if os.path.isfile(f'{D}/{f}'): shutil.copy(f'{D}/{f}', O)
import kanto_profile_runs as PR
s = open(PR.__file__).read(); a = "dict(cho=(22.5, 225), tat=(90, 270))"; assert s.count(a) == 1; M = f'{O}/mod'; os.makedirs(M, exist_ok=True); open(f'{M}/kanto_profile_runs.py', 'w').write(s.replace(a, f'dict(cho=({C0}, {C1}), tat=(90, {X}))'))
import subprocess; env = dict(os.environ, PYTHONPATH=f'{M}:{os.path.dirname(os.path.abspath(PR.__file__))}')
def go(p, *b): print('==', p, flush=True); subprocess.run([sys.executable, '-B', '-W', 'ignore', '-c', f"import sys, runpy; sys.argv = {[p, *b]!r}; sys.path[:0] = {env['PYTHONPATH'].split(':')!r}; runpy.run_path({p!r}, run_name='__main__')"], check=True, env=env)
R = os.path.dirname(os.path.abspath(PR.__file__))
go(f'{M}/kanto_profile_runs.py', HP, SPT, O, CP); go(f'{R}/kanto_profile_events.py', O); go(f'{R}/kanto_event_select.py', O)
