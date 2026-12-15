# localfront: 関東地方の局地前線の解析

## フォルダの構成
| フォルダ | 中身 |
|---|---|
| `data/` | 元データのZIP(羽田・成田の10分値、関東の時別値1990〜2025年、気象台等の10分値のテスト) |
| `1_haneda_narita/` | 第1段階(完了): 羽田・成田の風向急変の統計。まとめは `1_haneda_narita/REPORT.md` |
| `2_kanto_front/` | 第2段階(進行中): 関東全域の局地前線。**今の方法(格子法)** |
| `archive/` | 第2段階で試して採用しなかった方法(境界ペア、地点ごとの通過、停滞の追跡、閉じた等温線、三角形法など) |
| `NOTES.md` | 作業の記録(決めたこと・結果・経緯を時系列で) |

各段階のフォルダは `scripts/`(Python)、`data/`(数値の結果)、`figures/`(図)に分かれる。

## 今の方法(格子法)の流れ
1. 時別値の読み込み: `kanto_hourly_load.py data/関東地方の時別値.zip <キャッシュ.pkl>`(数分かかる)
2. 59地点(標高200 m以下)の気温と南風成分を0.05°格子に補間し、温度傾度を計算: `kanto_grid.py`
3. 冬の温度傾度の分布(上位5% = 22.6 ℃/100 km): `kanto_grid_clim.py` → `data/grad_climatology.md`
4. 前線ラインの検出と事例化(傾度上位5%以上・50 km以上・風の差2 m/s以上・3時間以上): `kanto_grid_detect.py`、16冬分は `kanto_grid_run_all.py`
5. 統計: `kanto_grid_stats.py`、セルごとの通過回数(0.05°): `kanto_grid_cells_count.py` → `kanto_grid_cells_count_plot.py`(地理院タイルに重ねる)
- 共通の関数: `kanto_common.py`(地点リストの読み込み)
- しきい値の根拠の図: `kanto_grid_thresholds.py` → `kanto_grid_thresholds_plot.py`(figures/thr_*.png)
- 検証: 目視のラベル `data/front_event_labels.csv`(条件の調整には使わない)、格子の細かさの確認 `grid_res_test.py`
- 説明図: `explain_gradient_simple.py`
- 10分値(気象台等)の読み込み: `kanto_load.py`、`kanto_stations.py`(速度を細かく見るときに使う予定)

スクリプトは、それぞれの `scripts/` フォルダの中で実行する(例: `cd 2_kanto_front/scripts && python3 kanto_grid_detect.py ...`)。
`archive/scripts` のスクリプトを動かすときは、`2_kanto_front/scripts` も読み込み先に加える(例: `PYTHONPATH=../../2_kanto_front/scripts python3 kanto_tri.py ...`)。
