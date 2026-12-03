# カップ把持を中間ゴールとする GPC 推論

LeWorldModel と stable-worldmodel の両方で `real_robot_multiview` を使用する。
設定例は `config/eval/flip_mug_sequential.yaml`。既存の `flip_mug.yaml` を継承し、
学習済みのマルチビュー WM と DP を読み込む。

## ゴール観測の指定

`gpc.sequential_goals.side` を `left` または `right` に設定する。
`goals.<side>.intermediate` にカップを把持した時点、`goals.<side>.final` にタスク達成時点の
観測を入れる。各ゴールで同じ時点の Overhead 画像、Wrist 画像、8次元の Proprio を指定する。
例えば左側の中間ゴールは次の形式になる。パスと数値は形式を示す例であり、実験には計測値を入れる。

```yaml
intermediate:
  goal_image_path: /data/flip_mug/left/grasp_overhead.png
  goal_wrist_image_path: /data/flip_mug/left/grasp_wrist.png
  goal_proprio: [0.50, 0.02, 0.12, 0.0, 0.0, 0.0, 1.0, 0.8]
```

Proprio の順序は `[x, y, z, qx, qy, qz, qw, gripper]`、位置は m、
グリッパーは 0 が開、1 が閉。推論時には選択した側の2ゴールを読み込む。

## 判定と候補評価

各観測ステップで、現在の Wrist 潜在と把持ゴールの Wrist 潜在の L2 距離を測る。
`wrist_threshold` 以下になった最初のステップで最終ゴールに切り替え、行動バッファの残りを破棄する。
最初の実観測がすでに条件を満たす場合は、最初の候補評価から最終ゴールを使う。
次のエピソードで両ゴールを再度符号化し、切り替え状態とログを初期化する。

RANK は WM の予測終端と使用中のゴールのモダリティ別 L2 **二乗**距離を評価する。
OPT も同じゴール・重みで最適化する。`weights.intermediate` と `weights.final` の
`lambda_overhead`、`lambda_wrist`、`lambda_prop` をそれぞれ設定する。初期値は
順に `(0, 1, 0)`、`(1, 1, 1)`。WM には全段階で3モダリティを入力する。

| 評価方式 | gpc.rank.enabled | gpc.opt.enabled |
| --- | --- | --- |
| RANK | true | false |
| OPT | false | true |
| RANK + OPT | true | true |

## オフライン計測と実行

画像と Proprio を設定後、LeWorldModel ディレクトリから次のように実行する。

```bash
python eval_real_robot.py --config-name flip_mug_sequential \
  gpc.sequential_goals.side=left \
  gpc.rank.enabled=true gpc.opt.enabled=false \
  eval.real_robot.dry_run=true eval.real_robot.dry_run_mode=chunk_rollout \
  eval.real_robot.dry_run_episode_idx=0
```

データセットは `eval.real_robot.dry_run_dataset_path` で指定する。
`wrist_threshold: null` では全実測フレームの距離を保存し、全候補を中間ゴールで評価する。
閾値を設定して同じエピソードを再生すると、チャンク途中での切り替えも確認できる。
実機では `eval.real_robot.dry_run=false`、`eval.real_robot.execute=true` とし、
`gpc.sequential_goals.wrist_threshold` にオフラインで決めた非負有限値を指定する。

オフラインの出力先は `<output_dir>/offline_gpc/chunk_rollout/episode_<ID>_*/`。
`chunk_rollout.h5`（実機では `rollout.h5`）の `sequential_goals` グループに次を記録する。

| キー | 内容 |
| --- | --- |
| step_idx, active_goal, wrist_l2 | 観測ごとの step、使用中のゴール、中間ゴールまでの Wrist L2 距離 |
| switch_step, switch_distance | 切り替えが発生した場合に保存するグループ属性 |
| evaluation_step | 候補を評価した step |
| overhead_cost, wrist_cost, prop_cost | 各評価・各候補の重み付け前の終端二乗距離 |
| weighted_total_cost | 使用中の段階の重みを適用した合計コスト |

実機の `rollout.h5` 直下の `action_chunk_start_steps` は、実行された行動チャンクの開始位置を `commanded_action` の 0 始まりインデックスで保存する。ゴール切り替えで途中破棄されたチャンクの次も新しい開始位置として記録する。位置と関節位置の比較図では、グリッパー補強が無効かつ `dp_execute_steps > 1` の場合、この境界で Commanded を分割し、`commanded_action[t]`（関節位置では `safe_qpos[t]`）と次の観測 `t+1` を対応させる。

`wrist_distance.png` に距離の推移と、指定された閾値および実際の切り替え位置を表示する。
実機での PNG 出力は `gpc.visualization_enabled=true` のときに有効になる。
