# localfront: 関東地方の局地前線の解析

## 今の状態(2026-12-25)
**局地前線の定義**: 海からの風が運ぶ暖気と、内陸にたまった浅い寒気との境界にできる、幅の狭い風と気温の不連続線。総観規模の前線そのものと、陸風だけによるものは除く。

**検出の条件(2026-12-25 にユーザーが確定)**: 11〜3月、2009/10〜2024/25 の16冬。検出316 − 人の判断で外した16 = **300事例**(確認済み43、未確認257)
1. 海からの風(毎時): 銚子が北北東〜南西で 5 m/s 以上、または館山が東〜西南西で 5 m/s 以上(Fujibe 1990・1992 の条件のうち、海からの流れ込みの部分)
2. 線(毎時。`kanto_front_line.py`): 前線形成関数(風が等温線を押し縮めて温度傾度を強める速さ)の帯の真ん中を通る等温線のうち、前線形成関数 1 ℃/100 km/時以上・温度傾度 上位20%(13.0 ℃/100 km)以上の部分が 50 km 以上(20 km までの途切れは可)。熊谷が線の暖かい側に入り、気温も線の上の平均より高い線は使わない(北・西の山すそに沿った、山と平野の気温差の線を減らすため)
3. 1 と 2 をどちらも満たす時刻が6時間以上続く(1時間の途切れは可)
4. 総観規模の前線の形(熊谷の寒気の層が600 m 以上の時刻が半分以上で、風向が上空へ反時計回りに30°以上。CAD型は除く)の24事例を外す。熊谷の上空の観測がない15事例は判定できないまま残している

- 位置・月と時刻・移動速度・停滞・空港・ブートストラップ・藤部の方法との比べ・上空の構造の確かめは、すべて300事例で作ってある(2026-12-25)。前の234事例の結果は `archive/6_profile_234events/`。
- しきい値を1つずつ変えた比べは `data/trial/threshold_sensitivity.csv`。事例数は変わるが、線の緯度と継続時間の中央値はほとんど変わらない。
- 答え合わせ(天気図などの判定。300事例): 局地前線 19/20、局地前線ではない 0/10、総観規模の前線 1/15。自動の検出(316)だけでは 19/20・3/10・8/15。
- CAD は分けない(300事例のうち34事例が、Ohara and Yamazaki (2024) の方法で見つけた CAD の期間と重なる)。
- **以前の条件(上位5%、226事例)のまま**のもの: 観測点を抜く試し(助言①)、風の条件の比べ(助言③)、条件を切り替えるページ(`3_explorer/`)。
- 残る課題: 257事例は目で未確認(2022年10月以降の48事例は天気図も手元にない)。**73事例は前線の線がほぼ鹿島灘の海岸だけ**(97%は大島が北寄りの風。北東の風の型)。観測点を抜く試しを今の条件でやり直していない。

## フォルダ
| フォルダ | 中身 |
|---|---|
| `data/` | 元データの ZIP(羽田・成田の10分値、関東の時別値、関東の10分値 2023/24冬 など) |
| `1_haneda_narita/` | 第1段階(完了): 羽田・成田の風向急変の統計。まとめは `REPORT.md` |
| `2_kanto_front/` | **第2段階(進行中): 関東の局地前線。今の方法だけを置く** |
| `3_explorer/` | 条件を変えながら結果を見るページと、そのデータを作るスクリプト |
| `archive/` | 採用しなかった方法と古い結果。テーマ別(`archive/README.md`) |
| `NOTES.md` | 作業の記録(決めたこと・結果・経緯を時系列で) |

`1_`・`2_` の中は `scripts/`(Python)、`data/`(数値の結果)、`figures/`(図)に分かれる。

## まず見る図とデータ(`2_kanto_front/`)
| 知りたいこと | 見るもの |
|---|---|
| 前線の線をどう引くか | `figures/1_method/explain_grid_method.png` |
| どこに多いか | `figures/2_frequency/events_map.png` |
| 何月・何時に多いか | `figures/2_frequency/events_month_hour.png`、`data/event_freq.md` |
| どこで速いか・止まるか、どちらへ進むか | `figures/3_speed/arrows_cells.png` |
| 300事例の一覧と速さ | `data/speed_spans.csv`(300事例の期間)、`data/speed_events.csv`(分類と速さ) |
| 検出した316事例と、外した16事例(番号は `event_numbers.csv` から引き継ぐ。10事例の目視の判定は `events_judged_new.csv`) | `data/event_exclusions.csv`(以前の226事例の判定は `events_226_judged.csv`) |

## スクリプト・結果・図の対応(`2_kanto_front/`)
△ = 以前の条件での確認(根拠の記録で、作り直しは不要)。

### 1. データを読む
| スクリプト | 役目 |
|---|---|
| `kanto_hourly_load.py` | 関東の時別値の ZIP → キャッシュ(pickle) |
| `kanto_10min_load.py` | 関東の10分値(2023/24冬) |
| `slp_load.py`、`station_pressure_load.py` | 海面気圧(`slp_hourly.csv.gz` など)、前橋・銚子の現地気圧 |
| `windprofiler_load.py` | ウィンドプロファイラ → `data/windprofiler/` |

### 2. 前線の線を引く(格子法)
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_common.py`、`kanto_grid.py`、`kanto_extend.py`、`kanto_dem.py` | 共通の関数(地点リスト、補間と温度傾度と線、線を海岸まで延ばす、標高) | |
| `kanto_nm_run.py` | 温度傾度の分布としきい値 | `nm_grad_hist.npz` |
| `kanto_nm_run_wind.py` | 候補の線(風の差つき) | `nm_runs.npz`、`nm_runs_wind.npz` |
| `kanto_front_line.py` | 線の引き方(前線形成関数の帯の真ん中の等温線) | |
| `explain_grid_panels.py` | 方法の説明図 | 図 `1_method/` |

### 3. 検出(300事例)
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_profile_hourly.py` → `kanto_profile_runs.py` | 毎時の海岸・熊谷の風と、11〜3月のすべての時刻の線 | `profile_hourly.csv.gz`、`profile_runs.csv.gz` |
| `kanto_profile_events.py`(`kanto_profile_eval.py` で答え合わせ) | 条件を当てはめて事例を作る(316事例) | `profile_events.csv` |
| `kanto_event_select.py` | 目で見て総観規模の前線などと判定した16事例を外す | `event_exclusions.csv`、`speed_spans.csv` |
| `kanto_profile_other.py` | 検出と同じ条件を4〜10月に当てはめる(193事例。目での確認はしていない) | `events_other.csv` |
| `kanto_line_continuity.py` | 線の飛び飛びの度合い | `line_continuity.csv` |
| `archive/4_condition_tests/scripts/` の `check_kashima_events.py`、`kanto_profile_tune.py`、`kanto_profile_tune2.py`、`kanto_warm_split.py` | 条件①の決め方の比べと、高温域が2つに分かれる度合い(前の271事例での試し) | `archive/4_condition_tests/data/katsuura_wind/` |

### 3b. 条件の根拠(以前の条件での試しを含む)
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_nm_compare.py` | 条件を変えて比べる。以前の226事例の一覧も作る △ | `nm_events_base.csv`、`nm_compare.md`、図 `2_frequency/nm_*` |
| `kanto_grid_thresholds.py`、`kanto_grid_thresholds_plot.py` | しきい値の根拠の図 △ | 図 `1_method/thr_*` |
| `kanto_thinning.py`、`kanto_thinning_summary.py` | 観測点を6地点抜いて検出し直す試し、1地点ずつ隠した気温の誤差(助言①) | `thinning/`(まとめは `summary.md`)、図 `4_compare/thinning_*` |
| `kanto_bootstrap.py` | 16冬を選び直して、場所・月・時刻・動き方・速さに95%の幅をつける(助言②) | `bootstrap/`(まとめは `summary.md`)、図 `4_compare/bootstrap_*` |
| `make_slide_reliability.py`、`make_slide_synoptic.py`、`make_slide_thresholds.py` | 説明スライド用の図(助言①②、総観規模の前線の形、しきい値) | (スライドに直接入れる。保存しない) |
| `kanto_nodv.py`、`kanto_wind_rule.py` | 風の条件を外す・変える試し(助言③) △ | `nodv_*`、`wind_rule_*`、図 `4_compare/` |
| `kanto_cad_ohara.py` | Ohara and Yamazaki (2024) の方法の CAD(85事例)と、300事例との重なり | `cad_ohara_*` |

目視のラベルは `data/front_event_labels.csv`(条件の調整には使わない)。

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
| `kanto_passage_speed_hourly.py`、`kanto_speed_hist.py`、`kanto_speed_compare.py` | 地点を通った時刻から出す速さ(方法2)と、分布の比べ | `passage*_hourly.csv`、`speed_hist.csv` |
| `kanto_speed_10min.py` | 10分値と時別値の速さの比べ | `speed_10min*` |
| `kanto_speed_drivers.py` | 前線を動かす風 | `speed_drivers_hourly.csv` |

### 6. 空港・藤部の方法・上空の風・天気図
| スクリプト | 役目 | 結果 |
|---|---|---|
| `kanto_airport_share.py` | 空港の風向急変のうち、事例の期間中の割合 | `airport_share.md` |
| `kanto_airport_arrival.py` | 空港に前線が来る時刻と速さ | `airport_arrival*`、`airport_passages.csv` |
| `kanto_missed_fronts.py` | 時別値で見逃す急変 △ | `missed_fronts*` |
| `kanto_fujibe.py`、`kanto_crossing.py` | 藤部 (1992) の方法との比べ(標高150 m未満の55地点) | `fujibe_*`、`crossing_*` |
| `windprofiler_criterion.py`、`windprofiler_compare.py`、`windprofiler_case_plot.py` | 上空の風との比べ(しきい値の比べは以前の条件 △) | `wp_compare*`、図 `5_windprofiler/` |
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
