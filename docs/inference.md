# 推論・予測実行ガイド (`uv run predict`)

本ドキュメントでは、学習済み構成を用いて最新日 $t$ から $+7$ 日後・$+14$ 日後の卸売中値（円/kg）および分位点予測区間（`q10` / `q50` / `q90`）を出力する推論 CLI（[src/predict.py](../src/predict.py)）の仕様と運用手順をまとめます。

> **評価ハーネスとの違い:**
> - `uv run eval`（[eval/run_eval.py](../eval/run_eval.py)）: Walk-Forward による過去期間の精度評価・リーク検査・スコアボード記録用
> - `uv run predict`（[src/predict.py](../src/predict.py)）: 指定基準日（デフォルトは DB 内の最新日）までの全データを厳格な Point-in-Time 条件で学習し、未来日の予測値を出力する推論用

---

## 1. 前提

`data/market.duckdb` が構築済みであること。未構築または最新化したい場合は `--refresh` オプションを付けることで市場日報・気象データの取得から予測まで一括実行できます。

---

## 2. 代表コマンド例

```bash
# 標準15品目（既定: configs/production.yaml）で最新日の +7d / +14d 予測を表形式で標準出力に表示
uv run predict

# CSV ファイルへ出力（拡張子 .csv / .json から形式を自動判定）
uv run predict --out data/processed/forecasts.csv

# 拡大29品目（青果17＋水産12）の予測を JSON 出力
uv run predict --config configs/production_expanded.yaml --out data/processed/forecasts_29.json

# 通年80品目（青果17＋水産63）の予測
uv run predict --config configs/production_yearround.yaml --out data/processed/forecasts_80.csv

# 準全157品目（青果73＋水産84、休眠中の季節品は自動スキップ）の予測
uv run predict --config configs/production_all.yaml --out data/processed/forecasts_all.csv

# 最新データの取得（市場日報CSV + Open-Meteo気象）から一括で予測を実行
uv run predict --refresh --out data/processed/forecasts.csv

# 過去日を基準日 t として Point-in-Time リプレイ（date > as-of の行を完全に遮断）
uv run predict --as-of 2026-10-24 --horizons 7

# デイリーホライズン（翌日 +1d / 翌々日 +2d）を予測
uv run predict --horizons 1 2
```

---

## 3. CLI オプション一覧

| オプション | 既定値 | 説明 |
|---|---|---|
| `--config` | `configs/production.yaml` | 使用する設定 YAML のパス（現行ベストへの運用ポインタ。過去実験の再現時は `configs/exp-*.yaml` を指定） |
| `--db` | YAML の `db_path` | 参照する DuckDB ファイルパスを上書き |
| `--as-of` | DB 内の最新日 | 基準日（`YYYY-MM-DD`）。`date <= as-of` のみを使用して学習・推論 |
| `--horizons` | YAML の `horizons` | 予測ホライズン（日数、複数指定可 例: `--horizons 7 14`） |
| `--out` | 未指定（標準出力） | 出力ファイルパス（親ディレクトリは自動作成） |
| `--format` | `--out` 拡張子から自動判定（未指定時は `table`） | 出力形式: `csv` / `json` / `table` |
| `--refresh` | `false` | 推論前に市場日報CSV・Open-Meteo 気象データを最新化 |
| `--refresh-start` | `2023-01-01` | `--refresh` 時の市場データ取得開始日 |
| `--log-path` | `<dbの親>/forecasts/ledger.duckdb` | 予測・実行証跡台帳のパス（`.duckdb` 推奨。`.jsonl` 指定時は従来形式で互換動作） |
| `--no-log` | `false` | 予測ログ・プロセス証跡ログの両方の自動追記を無効化 |
| `--max-stale-days` | YAML の `data.max_days_since_last_trade` | `days_since_last_trade` が閾値を超える休眠中の季節品を推論対象から除外 |

### 利用可能な運用設定（`configs/production*.yaml`）

| 設定ファイル | 対象品目数 | 取引額カバー（非`その他`） | 用途 |
|---|---:|---:|---|
| `configs/production.yaml`（既定） | 15品目（青果13＋水産2） | —（全体29.6%） | 軽量コア・ベンチマーク標準 |
| `configs/production_expanded.yaml` | 29品目（青果17＋水産12） | —（全体55.7%） | 主要青果＋主要水産 |
| `configs/production_yearround.yaml` | 80品目（青果17＋水産63） | 通年品目（開市率 ≥ 90%） | 休眠なしの通年全品目運用 |
| `configs/production_all.yaml` | 157品目（青果73＋水産84） | **99.99%**（季節品含む） | 準全品目運用（`max_days_since_last_trade: 14`） |

> ※ 同名異カテゴリ品目「かき」（青果の柿・水産の牡蠣）は `item_code` を `(item, category)` ペアで分離しています。`production_all.yaml` では YAML 内に `かき` を1回記載するだけで両カテゴリが個別に予測されます。

---

## 4. 出力スキーマ（CSV / JSON 共通）

| カラム名 | 型 | 単位 | 説明 |
|---|---|---|---|
| `run_id` | `string` | — | 設定 YAML 内の実体実験 ID（例: `exp-007`）。`production.yaml` 経由でもどの世代のモデルによる予測か追跡可能 |
| `origin_date` | `string` | `YYYY-MM-DD` | 予測起点日 $t$ |
| `horizon_days` | `int` | 日 | 予測ホライズン $h$（例: `7`, `14`） |
| `target_date` | `string` | `YYYY-MM-DD` | 予測対象日 $t + h$ |
| `category` | `string` | — | カテゴリ（`fresh` / `fish`） |
| `item` | `string` | — | 品名 |
| `current_price` | `float` | 円/kg | 予測起点日時点の直近卸売中値（`ffill_mid_price`） |
| `pred_price` | `float` | 円/kg | 点予測（中央値ベース） |
| `q10` | `float` | 円/kg | 下位10%予測区間（非交差保証済み） |
| `q50` | `float` | 円/kg | 中央値予測（非交差保証済み） |
| `q90` | `float` | 円/kg | 上位90%予測区間（非交差保証済み） |
| `expected_change_pct` | `float` | % | `current_price` に対する予測騰落率 |
| `days_since_last_trade` | `int` | 日 | `origin_date` 時点で直近取引日から経過した日数（休市日は `>= 1`） |

---

## 5. 予測ログの蓄積と事後監査 (`uv run audit`)

`uv run predict` は既定で、予測値・予測区間・構成モデル別内訳（`lgbm` / `catboost` / `ridge`）・`git_sha`・予測起点時点の Point-in-Time コンテキスト（直近 7/28 日入荷量平均、価格標準偏差、主産地構成比、直近気象）を列指向の専用 DuckDB 台帳 **`data/forecasts/ledger.duckdb`**（`forecast_history` テーブル）へ自動追記します。

- **旧 JSONL 台帳の自動移行:** 同じディレクトリに既存の `history.jsonl` / `runs.jsonl` があり `ledger.duckdb` が未作成の場合、初回アクセス時にトランザクションで自動移行され、元ファイルは `history.jsonl.migrated` / `runs.jsonl.migrated` へリネームされます。
- **後方互換性:** `--log-path data/forecasts/history.jsonl` のように `.jsonl` 拡張子を指定した場合は従来の JSONL 形式で読み書きします。

次回 DB 更新後に `uv run audit` を実行すると、`target_date` の開市日実績と突合して採点・原因分類を行い、`data/forecasts/audit_latest.md` と `audit_latest.json` を出力します（休市日は `market_closed` として誤差指標から除外）。

```bash
# DB を最新化してから過去予測を採点・原因監査
uv run audit --refresh

# 直近30日分のみ SQL で高速抽出して監査（全品目・長期運用向け）
uv run audit --days 30

# 期間・run_id・ホライズンを指定して監査
uv run audit --since 2026-10-01 --until 2026-12-31 --run-id exp-009 --horizon 7

# 重複整理と古いログの ZSTD Parquet 年次アーカイブ退避（365日超を data/forecasts/archive/ へ退避）
uv run audit --compact --retain-days 365
```

| 原因タグ | 意味 | 判定目安（`(origin_date, target_date]` の実績変化） |
|---|---|---|
| `supply_shock` | 入荷量急変 | 対象日入荷量の対 28 日平均変化が `±30%` 以上、または期間平均が `±25%` 以上 |
| `weather_shock` | 天候急変 | 産地加重の気温差が `±4.0℃` 以上、期間降水合計 `50mm` 以上、または日照比 `0.50` 以下 |
| `origin_shift` | 産地構成変化 | 主産地シェアの全変動距離（TV 距離）が `0.35` 以上 |
| `model_bias` | モデル要因 | 上記の外生要因がない状態で `|APE| >= 15%` または `q10–q90` 区間外 |
| `interval_miss` | 区間逸脱 | `q10–q90` 区間の外側に着地 |
| `market_closed` | 休市日 | 対象日が休市日（採点対象外） |

レポート末尾の「改善アクション候補」および構成モデル別 `wMAPE` 比較は、そのまま `AGENTS.md` の改善ループ（Step 1: Hypothesize）の入力として活用できます。

### プロセス・コード監査ログ（`process_runs` テーブル）

`uv run predict` は予測値台帳（`forecast_history`）と同じ **`ledger.duckdb`** 内の `process_runs` テーブル（`.jsonl` 指定時は同ディレクトリの `runs.jsonl`）に、同一 `forecast_id` で紐付く実行証跡ログを自動追記します（失敗時もエラー詳細と失敗ステージを記録）。

- **コード・環境証跡:** `git_sha` / `git_branch` / `git_dirty` / `dirty_files`、保護領域 `eval/` の SHA-256、`src/` 層別（`ingest` / `features` / `models` / `audit` / `predict`）ハッシュ、`config_sha256`、主要パッケージ版
- **データ・整合性:** `data_fingerprint`、各テーブル行数・日付範囲、気象ラグ日数、Point-in-Time 因果性ゲート（`date <= as_of`、`target_date <= as_of`）、予測区間非交差・正値有限チェック
- **特徴量・実行トレース:** ホライズンごとの `feature_cols_sha256`、学習期間、欠損率20%超の特徴量、各ステージ所要時間

`uv run audit` は実績が未確定の段階でも `process_runs`（または `runs.jsonl`）を検査し、`eval/` 整合性・未コミット実行・因果違反・連続実行間の変更ドリフト・コード版別（`git_sha`）ライブ `wMAPE` を「プロセス・コード監査」セクションへ出力します。

### 移動平均観点での評価

40種の移動平均ベースライン比較（暦日・開市日 SMA/EMA、窓幅 `2〜56`）で最良だった **`cal_ema_2d`（暦日2日EMA）** を Best MA 基準として、`uv run audit` は以下を自動出力します（いずれも `date <= origin_date` のみで算出）。

- **ホライズン別比較:** モデル `wMAPE` vs `cal_ema_2d`、方向的中率（全変動・3%超変動）、開市5日線・25日線の上下判定一致率
- **トレンド局面別精度:** `open_sma_5t / open_sma_25t`（開市5日線≒1週間 vs 開市25日線≒1ヶ月）で上昇（`uptrend`: `+2%`超）・レンジ（`range`: `±2%`）・下落（`downtrend`: `-2%`未満）に分類した `wMAPE` 比較

---

## 6. 外部スケジューラからの連携・運用上の注意点

### cron 呼び出し例（毎週月曜 07:00 JST）

```cron
0 7 * * 1 cd /path/to/tokyo-market-eval && uv run predict --refresh --out data/processed/forecasts_$(date +\%F).csv
```

- **終了コード:** 正常終了は `0`、設定エラー・DB 欠損・データ取得失敗・推論エラー時はエラーログ出力のうえ `1` を返します。
- **データ公開ラグ:**
  - 東京都中央卸売市場日報の年間一括CSV（当年度分）は月次バッチ更新のため、`--refresh`（または `fetch_market`）実行時に年間CSV末尾より新しい開市日データを東京都中央卸売市場日報サイト（`shijou-nippo.metro.tokyo.lg.jp`）の公式日次CSVから自動補完します（年間CSVと重複しないよう末尾以降のみ取得。無効化する場合は `fetch_market --no-recent` を指定）。
  - Open-Meteo Historical Archive API は直近約 5 日分の確定値にラグがあるため、履歴期間は Archive API 値を優先したうえで、直近の未確定期間（予測起点日以前・当日以下）のみ Open-Meteo Forecast API の過去実績（`past_days`）で補完します。取得失敗時は因果的な Forward Fill にフォールバックします。
- **Point-in-Time 保証:** `--as-of` を指定すると、`market_daily_panel`・`item_daily_origins`・`weather_daily` の3テーブルすべてを特徴量生成前に `date <= as-of` で遮断し、学習ターゲットも `target_date <= as-of` のみに制限します。
