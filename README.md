# localfront: 関東地方の局地前線の解析

## 今の状態(2027-01-02)
**局地前線の定義**: 海からの風が運ぶ暖気と、内陸にたまった浅い寒気との境界にできる、幅の狭い風と気温の不連続線。総観規模の前線そのものと、陸風だけによるものは除く。

**検出の条件(2027-01-01 にユーザーが採用。地点の観測だけで決まり、格子の補間や線の引き方によらない)**: 11〜3月、2009/10〜2024/25 の16冬。**① と ② が同時に6時間以上続く**(1時間の途切れは可)もの = 368。そこから総観規模の前線などを除いて **313事例**(目で確認済み52、未確認261)
1. ① 海からの風: 銚子が北北東〜南西で 5 m/s 以上、または館山が東〜西で 5 m/s 以上(Fujibe 1990・1992 の条件のうち、海からの流れ込みの部分。館山だけ、岡 (2026) と同じ西まで広げた。西岸の館山では西風も海を渡ってくるため。銚子の西南西〜西は陸の上を通ってくるので広げない)
2. ② 気温と風の不連続(`kanto_pair_count.py` → `data/pair_count.csv.gz`): **北緯36.5度より南の52地点のうち、次の3つをすべて満たす隣どうしの2地点(ドロネーの三角形の網、40 km 以内)の組が、同時に2組以上ある**(北の大田原・北茨城・大子・那須烏山・常陸大宮・鹿沼・日立・宇都宮は、冬の冷気がたまる谷などの気温差を数えてしまうので使わない。2組 = 線が三角形を1つ通り抜けると辺を2本横切る。同じ日の前の版は全60地点・3組以上で190事例 = a755ae0)
   - 気温差が 5 ℃以上(10 km より近い組だけ 10 km あたりに直す。沿岸前線の定義 約5〜10 ℃/10 km による)
   - 暖かい側の地点に海からの風(南風か東風の成分)がある(0 より大きい)。冷たい側の風向は問わない(2027-01-02 までは、冷たい側に同じ成分がないことも求めていて 287事例 = e29af16。南南西の強い風と西南西の弱い風のように、ぶつかっている組も落ちるのでやめた)
   - 2地点の風がぶつかるか、**反対向きに**低気圧性にすれ違う(風の強さは問わない。2027-01-02 までは 1 m/s を境にしていて 257事例 = c77dccf。同じ向きの風で速さだけが違う組は、冷たい側が風下で弱ければ「ぶつかる」として数え、すれ違いには数えない。静穏 = 風速 0.2 m/s 以下で風向の記録がない地点は、風0とする。**冷たい側が静穏の組は、向きがないのですれ違いには数えず、ぶつかるときだけ数える**。2027-01-02 まではすれ違いにも数えていて 317事例 = a312b95)
   - 組が1本の線に並ぶことは求めないので、前線から離れた組も数えることがある
3. 除くもの: 総観規模の前線の形(熊谷の寒気の層が600 m 以上の時刻が半分以上で、風向が上空へ反時計回りに30°以上。CAD型と、目で局地前線と確かめた事例は除かない)30、天気図などによる人の判断20(総観規模の前線13、局地前線ではない7)、寒冷前線が入る前で切ると①②を満たさなくなる5。熊谷の上空の観測がない18事例は、自動では判定できないまま残している

**不連続線の引き方(`kanto_front_line.py`。前線の位置を描く道具で、事例を選ぶ条件には使わない)**: 0.5 ℃おきの等温線のうち、**風の境目が20 km以内に並び、暖気側が海からの風の来る側を向く部分**(20 km までの途切れは可)を候補にし、1時刻に1本、**温度傾度の合計(線に沿った平均 × 長さ)が一番大きいもの**を選ぶ。5 ℃以上の隣どうしの組と交わる線だけを使う。暖気側の向きは、南風の境目なら南寄り、東風の境目なら東寄り。風の境目 = 南風成分か東風成分が、寒気側の 1 m/s 未満から暖気側の 1 m/s 以上に変わる所(気温と風は 10 km の幅でならす)。続く時刻の線の離れは **20 km以内**。つながる線がないときは離れた線に移ることがあり(313事例で53時刻、41事例)、その時刻の速さは求めない。線は等温線そのもので、動かさない。熊谷が線の暖かい側に入り、気温も線の上の平均より高い線と、10 km より短い切れ端は使わない。2026-12-31 までは、この線が50 km 以上続くことと、線をはさむ組が5 ℃以上あることを検出の条件にしていた(355 → 294事例。その版は 2add982)

**下の結果(図とスライドの結果の部分)は、まだ1つ前の条件の300事例の値**。目視の確認が終わってから、313事例をもとにまとめて作り直す。速さの表(`speed_*.csv`)とビューアは313事例になっている。前線の位置と速さ、ビューアに描く線は、5 ℃以上の組と少なくとも1つ交わる線だけ(`kanto_strong_lines.py`。2026-12-28)。

- 位置・月と時刻・移動速度・停滞・空港・ブートストラップ・藤部の方法との比べ・上空の構造の確かめは、すべて300事例で作ってある(2026-12-25)。
- しきい値を1つずつ変えた比べは `data/threshold_sensitivity.csv`。事例数は変わるが、線の緯度と継続時間の中央値はほとんど変わらない。
- 答え合わせ(天気図などの判定。300事例): 局地前線 19/20、局地前線ではない 0/10、総観規模の前線 1/15。自動の検出(316)だけでは 19/20・3/10・8/15。
- CAD は分けない(300事例のうち34事例が、Ohara and Yamazaki (2024) の方法で見つけた CAD の期間と重なる)。
- **以前の条件(上位5%、226事例)のまま**のもの: 観測点を抜く試し(助言①)、風の条件の比べ(助言③)。
- **関東の10分値は扱わない**(2026-12-25)。前線の位置と速さは時別値だけで求める。10分値は、羽田・成田の風向急変の統計だけに使う。
- **速さの注意(2026-12-30)**: 事例の動きの大きさの中央値は 2.9 km/h。大きな飛びは20 km以内の条件でなくしたが、選ばれる等温線の温度が前の時刻から変わると、実際の動きより速く出ることがある(1 ℃以上変わる時刻の速さの中央値は 4.7 km/h、同じ等温線が続く時刻は 3.1 km/h。以前の前線形成関数の線では約2.7倍の差だった)。速さの結果を使う前に、直すかどうかを決める。
- 残る課題: 292事例は目で未確認(2022年10月以降の58事例は天気図も手元にない)。300事例のときは、**73事例は前線の線がほぼ鹿島灘の海岸だけ**(97%は大島が北寄りの風。北東の風の型)。観測点を抜く試しを今の条件でやり直していない。

## フォルダ
| フォルダ | 中身 |
|---|---|
| `data/` | 元データの ZIP(羽田・成田の10分値、関東の時別値、関東の10分値 2023/24冬(今は使わない)など) |
| `1_haneda_narita/` | 第1段階(完了): 羽田・成田の風向急変の統計。まとめは `REPORT.md` |
| `2_kanto_front/` | **第2段階(進行中): 関東の局地前線。今の方法だけを置く** |
| `NOTES.md` | 作業の記録(決めたこと・結果・経緯を時系列で) |

`1_`・`2_` の中は `scripts/`(Python)、`data/`(数値の結果)、`figures/`(図)に分かれる。

## まず見る図とデータ(`2_kanto_front/`)
| 知りたいこと | 見るもの |
|---|---|
| 前線の線をどう引くか | `figures/1_method/explain_grid_method.png` |
| どこに多いか | `figures/2_frequency/events_map.png` |
| 何月・何時に多いか | `figures/2_frequency/events_month_hour.png`、`data/event_freq.md` |
| どこで速いか・止まるか、どちらへ進むか | `figures/3_speed/arrows_cells.png` |
| 313事例の一覧と速さ | `data/speed_spans.csv`(局地前線313事例の期間)、`data/speed_events.csv`(分類と速さ) |
| ①②を満たす事例の一覧と、外した理由(番号は、313事例が古い順に1〜313、以前の条件だけの事例は501から、外した事例は901から。目視の判定は `events_judged_new.csv`。以前の番号との対応は `event_number_map_313.csv`) | `data/event_exclusions.csv`(以前の226事例の判定は `events_226_judged.csv`) |

## スクリプト・結果・図の対応(`2_kanto_front/`)
△ = 以前の条件での確認(根拠の記録で、作り直しは不要)。

採用しなかった方法・以前の条件の結果は、2026-12-25 に削除した。見たいときは、消す前のコミット `b96880c` から取り出せる(例: `git show b96880c:archive/README.md`)。スクリプトの説明にある `b96880c:archive/...` も同じ意味。

### 1. データを読む
| スクリプト | 役目 |
|---|---|
| `kanto_hourly_load.py` | 関東の時別値の ZIP → キャッシュ(pickle)。静穏(0.2 m/s 以下で風向なし)の風速は 0.0 にそろえる |
| `slp_load.py`、`station_pressure_load.py` | 海面気圧(`slp_hourly.csv.gz` など)、前橋・銚子の現地気圧 |
| `windprofiler_load.py` | ウィンドプロファイラ → `data/windprofiler/` |

### 2. 前線の線を引く(格子法)
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_common.py`、`kanto_grid.py`、`kanto_extend.py`、`kanto_dem.py` | 共通の関数(地点リスト、補間と温度傾度と線、線を海岸まで延ばす、標高) | |
| `kanto_nm_run.py` | 温度傾度の分布としきい値 | `nm_grad_hist.npz` |
| `kanto_nm_run_wind.py` | 候補の線(風の差つき) | `nm_runs.npz`、`nm_runs_wind.npz` |
| `kanto_front_line.py` | 線の引き方(風の境目と並ぶ等温線のうち、温度傾度が一番大きいもの。以前の方法も `f_lines`・`band_lines` に残す) | |
| `explain_grid_panels.py` | 方法の説明図 | 図 `1_method/` |

### 3. 検出(300事例)
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_profile_hourly.py` → `kanto_profile_runs.py` | 毎時の海岸・熊谷の風と、11〜3月のすべての時刻の線 | `profile_hourly.csv.gz`、`profile_runs.csv.gz` |
| `kanto_pair_count.py`(`kanto_pair_span.py` の関数を使う) | 検出の条件②: 気温と風がどちらも不連続な組の数(毎時、北緯36.5度より南) | `pair_count.csv.gz` |
| `kanto_profile_events.py`(`kanto_profile_eval.py` で答え合わせ) | 条件①②を当てはめて事例を作る(307事例、総観規模の前線の形27を除いて280事例) | `profile_events.csv` |
| `kanto_event_select.py` | 目で見て総観規模の前線などと判定した事例と、寒冷前線の前で切って足りなくなる事例の計22を外す | `event_exclusions.csv`、`speed_spans.csv` |
| `kanto_profile_other.py` | 300事例のときの条件を4〜10月に当てはめる(193事例。目での確認はしていない) | `events_other.csv` |
| `kanto_line_continuity.py` | 線の飛び飛びの度合い | `line_continuity.csv` |

### 3b. 条件の根拠(以前の条件での試しを含む)
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_threshold_lines.py` → `kanto_threshold_sensitivity.py` | しきい値(海からの風、温度傾度、前線形成関数)を1つずつ変えた比べ | `threshold_sensitivity.csv`(確認済みの前線は `events_275_judged.csv`) |
| `kanto_ff_peak_vs_line.py`、`kanto_line_cross_section.py`、`kanto_ff_terms.py` | 線の引き方の根拠: 前線形成関数の山の頂上に引いた場合との比べ、線の両側の気温と風、式の各項の大きさ | 図 `1_method/ff_peak_vs_line.png`、`line_cross_section.png` |
| `kanto_thinning.py`、`kanto_thinning_summary.py` | 観測点を6地点抜いて検出し直す試し、1地点ずつ隠した気温の誤差(助言①) | `thinning/`(まとめは `summary.md`)、図 `4_compare/thinning_*` |
| `kanto_bootstrap.py` | 16冬を選び直して、場所・月・時刻・動き方・速さに95%の幅をつける(助言②) | `bootstrap/`(まとめは `summary.md`)、図 `4_compare/bootstrap_*` |
| `make_slide_reliability.py`、`make_slide_synoptic.py`、`make_slide_thresholds.py` | 説明スライド用の図(助言①②、総観規模の前線の形、しきい値) | (スライドに直接入れる。保存しない) |
| `kanto_nodv.py`、`kanto_wind_rule.py` | 風の条件を外す・変える試し(助言③) △ | `nodv_*`、`wind_rule_*`、図 `4_compare/` |
| `kanto_cad_ohara.py` | Ohara and Yamazaki (2024) の方法の CAD(86事例)と、局地前線の事例との重なり | `cad_ohara_*` |

目視のラベルは `data/front_event_labels.csv`(条件の調整には使わない)。 CAD の判定(ユーザー)は `cad_checklist_judged.xlsx`、`cad_chart_labels.csv`、`cad_226_labels.csv`。以前の226事例の一覧は `speed_events_226.csv`。

### 4. どこに・いつ多いか
| スクリプト | 結果 |
|---|---|
| `kanto_event_freq.py` | `event_freq.md`、`event_freq_cells.csv`、図 `2_frequency/events_map.png`、`events_month_hour.png` |
| `kanto_grid_detect.py`、`kanto_grid_cells.py`、`kanto_grid_cells_count.py`、`kanto_grid_cells_split.py`、`kanto_grid_cells_gsi.py` | 上のスクリプトが使う関数 |

### 5. 位置と移動速度
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_speed.py` → `kanto_speed_summary.py`(先に `kanto_event_select.py`) | 1時間ごとの位置と速さ、停滞と移動の比較 | `speed_hourly.csv`、`speed_events.csv`、`speed_summary.md` |
| `kanto_speed_arrows.py` → `kanto_speed_cells.py`(分け方) → `kanto_speed_map_bytype.py` | その格子にいた前線が次の1時間にどちらへ何km動くかを、格子ごと・事例ごとに計算。2 km/h 未満は停滞、以上は暖気移流・寒気移流。矢印の図と色の地図 | `speed_cell_events.csv.gz`、`speed_map_bytype.*`、図 `3_speed/arrows_cells.png`、`speed_map_bytype_relief.png` |
| `kanto_speed_map.py` | 線の点ごとの速度(1時間・3時間、移動の真ん中の位置)。八溝山地の解析で使う | `speed_points_w*.csv.gz`、図 `3_speed/speed_map.png` |
| `explain_speed_cell.py` | 1つの格子の速度と分類の決め方の説明図(実例) | 図 `1_method/explain_speed_cell.png` |
| `explain_cell_arrows.py` | 1つの格子を通った全事例の、1時間の移動を矢印で重ねた図 | 図 `1_method/cell_arrows_*.png` |
| `explain_cell_phases.py` | 1つの格子で、1つの事例が暖気移流→停滞→寒気移流と変わる実例の図 | 図 `1_method/cell_phases.png` |
| `kanto_yamizo_drainage.py` | 八溝山地の冷気流 | `yamizo_drainage.md` |
| `kanto_stall_terrain.py` | 停滞しやすい所と地形 | `stall_terrain_*` |
| `kanto_onset.py` | 動き出す前の様子 | `onset_*` |
| `kanto_ew_motion.py`、`kanto_ew_passage.py` | 西側と東側の動き方 | `ew_*` |
| `kanto_passage_speed_hourly.py`、`kanto_speed_compare.py` | 地点を通った時刻から出す速さ(方法2)と、分布の比べ | `passage*_hourly.csv` |
| `kanto_speed_drivers.py` | 前線を動かす風 | `speed_drivers_hourly.csv` |

### 6. 空港・藤部の方法・上空の風・天気図
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_airport_share.py` | 空港の風向急変のうち、事例の期間中の割合 | `airport_share.md` |
| `kanto_missed_fronts.py` | 時別値で見逃す急変 △ | `missed_fronts*` |
| `kanto_fujibe.py`、`kanto_crossing.py` | 藤部 (1992) の方法との比べ(標高150 m未満の55地点) | `fujibe_*`、`crossing_*` |
| `windprofiler_criterion.py`、`windprofiler_case_plot.py` | 上空に前線の縦の構造があるかの判定と、1事例の時間高度断面の図 | `wp_front_structure_hourly.csv`、図 `5_windprofiler/wp_case_20231215.png` |
| `windprofiler_check_events.py` | 300事例の時刻に、上空にも前線の構造があるか | `wp_check_events.md` |
| `kanto_wp_depth.py`、`kanto_synoptic_clues.py`、`make_synoptic_checklist.py` | 天気図で確かめるための手がかりと一覧表(助言④) | `wp_depth_*`、`synoptic_*` |
| `synoptic_chart_sheets.py`、`synoptic_chart_distance.py`、`synoptic_chart_match.py` → `synoptic_chart_draft.py` | 助言④。天気図の画像(別のリポジトリ weather-pattern-classification-data)を事例ごとに並べ、描かれた前線と関東・検出した線の距離を色から測り、3つに分ける下書きを作る | `synoptic_chart_distance.csv`、`synoptic_chart_match.csv`、`synoptic_draft_all.csv`(182事例)、`synoptic_draft47.xlsx` |
| `synoptic_judged.py` → `synoptic_judged_features.py` → `synoptic_judged_plot.py` | 助言④のユーザーの判定(47事例)を整理し、上空の風などの観測値で見分けられるかを調べる | `synoptic_draft47_judged.xlsx`(記入済み)、`synoptic_judged.csv`、`synoptic_judged_features.csv`、図 `5_windprofiler/judged_upper_wind.png` |
| `synoptic_judged_kumagaya.py` → `synoptic_judged_kumagaya_plot.py` | 熊谷・水戸・勝浦のプロファイラを高さごとに、ユーザーの判定と比べる | `synoptic_judged_profiles.csv.gz`、図 `5_windprofiler/judged_kumagaya.png` |

### 7. 事例ビューア(`viewer/`)
`make_viewer_events.py`(300事例と論文の方法の CAD 85事例、分類と印。中で `make_viewer_data.py` を使う)→ `make_viewer_add_slp.py`(等圧線)。
背景は `make_viewer_relief.py`、上空の風の入れ直しは `make_viewer_add_wp.py`。`ev_*.json` などは大きいので、リポジトリには入れていない。

## 動かし方
それぞれの `scripts/` フォルダの中で実行する。使い方は各スクリプトの先頭に書いてある。
例: `cd 2_kanto_front/scripts && python3 kanto_speed.py ...`
