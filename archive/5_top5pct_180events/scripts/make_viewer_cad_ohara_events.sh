#!/bin/bash
# 論文の方法の CAD(cad_ohara_events.csv、85事例)を、前線の条件なしでビューアに入れる(番号 1001〜、分類 cadoh)。
# 各事例を make_viewer_ewwarm.py で作り(黒い太線 = 上位5%以上で50 km以上の線、風の差は見ない)、events.json にまとめ、
# 226事例の前線と重なる番号(fr)を足し、make_viewer_add_slp.py で等圧線を加える。
# 使い方: bash make_viewer_cad_ohara_events.sh <hourly.pkl> <作業フォルダ>   (2_kanto_front/scripts で実行)
PK=$1; W=$2; mkdir -p $W
python3 -c "
import pandas as pd
E=pd.read_csv('../data/cad_ohara_events.csv')
for i,r in E.iterrows(): print(f'{r.start}:00 {r.end}:00 {1001+i}')" > $W/jobs.txt
run() { d=$W/j$5; mkdir -p $d; cp ../viewer/events.json $d/
  python3 -W ignore make_viewer_ewwarm.py $PK ../data/kanto_amedas_stations_alt200.csv ../data $d "$1 $2" "$3 $4" $5 cadoh > $d/log 2>&1; }
export -f run; export W PK
xargs -P 4 -L 1 bash -c 'run "$@"' _ < $W/jobs.txt
cp $W/j*/ev_*.json ../viewer/
python3 - "$W" <<'P'
import sys, json, pandas as pd
W = sys.argv[1]; M = json.load(open('../viewer/events.json'))
M['events'] = [e for e in M['events'] if e.get('cls') != 'cadoh']; F = [e for e in M['events'] if e['id'] < 1000]
for i in range(len(pd.read_csv('../data/cad_ohara_events.csv'))):
    eid = 1001 + i; e = [x for x in json.load(open(f'{W}/j{eid}/events.json'))['events'] if x['id'] == eid][0]
    a, b = pd.Timestamp(e['start']), pd.Timestamp(e['end'])
    e['fr'] = [f['id'] for f in F if pd.Timestamp(f['start']) <= b and pd.Timestamp(f['end']) >= a]; M['events'].append(e)
json.dump(M, open('../viewer/events.json', 'w'), ensure_ascii=False, separators=(',', ':'))
P
python3 -W ignore make_viewer_add_slp.py ../data ../viewer $(seq -s, 1001 1085)
