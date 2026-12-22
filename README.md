# localfront: 関東地方の局地前線の解析

## フォルダの構成
| フォルダ | 中身 |
|---|---|
| `data/` | 元データのZIP(羽田・成田の10分値、関東の時別値1990〜2025年、関東の10分値 2023/24冬 など) |
| `1_haneda_narita/` | 第1段階(完了): 羽田・成田の風向急変の統計。まとめは `1_haneda_narita/REPORT.md` |
| `2_kanto_front/` | 第2段階(進行中): 関東全域の局地前線。**今の方法(格子法)**。進捗のまとめは `PROGRESS_2026-12-17.md` |
| `3_explorer/` | 結果を条件を変えながら見るページ(`page/`)と、そのデータを作るスクリプト |
| `archive/` | 試して採用しなかった方法(境界ペア、三角形法、地点ごとの検出、藤部の方法+α など)と、古くなった図・スクリプト・テストの結果 |
| `NOTES.md` | 作業の記録(決めたこと・結果・経緯を時系列で) |

各段階のフォルダは `scripts/`(Python)、`data/`(数値の結果)、`figures/`(図)に分かれる。

## 2_kanto_front/figures(図)の分け方
| フォルダ | 図 | 中身 |
|---|---|---|
| `1_method/` | `explain_grid_method.png` | 格子法で前線ラインを引くまでの流れ(補間 → 温度傾度 → 線の位置) |
| | `thr_gradient.png`、`thr_length_wind.png`、`thr_sensitivity.png` | しきい値(温度傾度・長さ・風の差)の根拠と、変えたときの影響 |
| `2_frequency/` | `grid_cells_winter.png`、`grid_cells_winter_time.png`、`grid_cells_months.png` | 5 km格子ごとの前線の通過回数(冬全体、時間帯別、月別) |
| | `grid_front_monthly_bar.png`、`grid_front_stats.png` | 月別・時刻別などの事例数 |
| | `nm_maps_base.png`、`nm_maps_27_dur3.png`、`nm_maps_27_dur6.png`、`nm_robustness.png` | 11〜3月に広げた通過回数の地図と、条件を変えても結果が変わらないかの確認 |
| `3_speed/` | `speed_map_bytype.png`、`speed_map_bytype_relief.png` | 場所ごとの速さ(前進・停滞・後退)、標高つき |
| | `speed_compare.png`、`speed_hist.png`、`passage_speed_hist.png` | 速さの分布(方法1 = 線の動き、方法2 = 地点を通った時刻) |
| | `speed_10min.png` | 10分値と時別値の速さの比べ |
| | `ew_motion.png` | 前線の西側と東側の動き方 |
| | `onset_composite.png`、`speed_conditions.png` | 動き出す前の様子、速さと条件の関係 |
| | `airport_arrival.png` | 空港(羽田・成田)に前線が来る時刻と速さ |
| | `stall_terrain.png`、`yamizo_drainage.png` | 停滞しやすい所と地形、八溝山地の冷気流 |
| | `speed_map.png` | 場所ごとの速さ(分ける前の版) |
| `4_compare/` | `crossing_vs_fujibe.png` | 藤部(1992)の方法との比べ |
| | `oka_method.png` | 岡(2026)の方法の再現(16冬) |
| | `nodv_maps.png` | 風の差の条件を外したときの地図(先生の助言③)
| | `orientation_added_lines.png` | 東西方向の風の違いも使った場合に増える線の確認(採用しない) |
| `5_windprofiler/` | `wp_compare.png`、`wp_case_*.png` | ウィンドプロファイラ(上空の風)との比べ、事例ごとの図 |

## 今の方法(格子法)の流れ
1. 時別値の読み込み: `kanto_hourly_load.py data/関東地方の時別値.zip <キャッシュ.pkl>`(数分かかる)
2. 60地点(標高200 m以下)の気温と風(南風成分・東風成分)を0.05°格子に補間し、温度傾度を計算: `kanto_grid.py`
   - 風の条件(2026-12-21 から): 前線ラインの暖かい側(15 km)の風が冷たい側(15 km)より、南風成分か東風成分のどちらかで 2 m/s 以上強い
     (`kanto_grid.wind_ok`)。関東では南と東が海なので「暖かい側で海から吹き込む風が強い」という意味。東風成分を加えたのは、暖かい側が東風の CAD の前線も拾うため
3. 16冬(2009/10〜2024/25、11〜3月)の温度傾度の分布としきい値(上位10・5・3%): `kanto_nm_run.py` → `data/nm_grad_hist.npz`。
   候補ライン(南風成分の差 dv と東風成分の差 de つき): `kanto_nm_run_wind.py` → `data/nm_runs.npz`、`data/nm_runs_wind.npz`
4. 前線の事例(上位5% = 21.6 ℃/100 km 以上・50 km以上・風の差(南風成分か東風成分)2 m/s以上・6時間以上、226事例)と速さ: `kanto_speed.py` → `data/speed_spans.csv`、`speed_hourly.csv`
   - 2026-12-22 にこの条件で確定。CAD は分けない(226事例のうち9事例が CAD の期間と重なる)
5. 統計と図: 上の表の各図を作るスクリプト(図の名前と同じ名前のスクリプト。出力先は `figures/` を渡すと、その中のフォルダに書く)
- 共通の関数: `kanto_common.py`(地点リストの読み込み)、`kanto_extend.py`(線を海岸まで延ばす)、`kanto_dem.py`(標高)
- 検証: 目視のラベル `data/front_event_labels.csv`(条件の調整には使わない)
- 説明図: `explain_grid_method.py <hourly.pkl> <stations.csv> ../data/nm_runs.npz ../figures/1_method/explain_grid_method.png`
- 事例ビューア: `make_viewer_data.py`(`viewer/` に書く。ev_*.json と map.jpg は大きいのでリポジトリには入れていない)
- 10分値の読み込み: `kanto_10min_load.py`

スクリプトは、それぞれの `scripts/` フォルダの中で実行する(例: `cd 2_kanto_front/scripts && python3 kanto_speed.py ...`)。
`archive/scripts` のスクリプトを動かすときは、`2_kanto_front/scripts` も読み込み先に加える(例: `PYTHONPATH=../../2_kanto_front/scripts python3 kanto_tri.py ...`)。
