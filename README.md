# tokyo-market-eval

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/database-DuckDB-yellow.svg)](https://duckdb.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**東京都中央卸売市場（青果・水産）の卸売相場を予測し、モデルの改善ループを定量評価し続けるオープンベンチマーク基盤。**

本リポジトリは **AI駆動開発（AI-Driven Development）** を前提に設計されています。人間とAIエージェントが共通の評価ハーネス（Evaluation Harness）と厳格な時系列ルールのもとで、特徴量・モデルの改善サイクルを高速かつ再現可能に回し続けることを目的としています。

---

## 🎯 Motivation

日本の卸売市場では、金融市場と同様に「日次の価格（高値・中値・安値）× 出来高（入荷量）」が公的オープンデータとして毎日公開されています。一方で、気候変動・産地天候・季節性を組み込んだオープンな予測ベンチマークは十分に整備されていません。

`tokyo-market-eval` は以下を実現します：

- **Clean Data Pipeline:** 帳票形式の市場日報CSVを自動取得・正規化し、DuckDB / Parquet に蓄積
- **Strict Out-of-Sample (OOS) Evaluation:** 未来リーク（Look-ahead Bias）を構造的に防ぐ Walk-Forward 検証
- **Autonomous Improvement Loop:** 1コマンドでスコアを算出し、AIエージェントが仮説検証を自律実行できる設計

---

## 🤖 AI-Driven Development Protocol

本リポジトリは、AIコーディングエージェントが安全かつ継続的に精度改善を行うため、**「評価基盤（不変）」と「探索領域（可変）」を明確に分離**しています。

### 改善ループ（The Loop）

1. **Hypothesize:** `experiments/scoreboard.md` と直近の誤差分析ログを読み、次の改善仮説を立てる
2. **Implement:** `src/features/` または `src/models/` に変更を加える
3. **Evaluate:** 固定の評価コマンド（`uv run eval`）を実行し、OOSスコアとリーク検査を通過させる
4. **Decide & Log:** ベースラインを上回った場合のみ採用し、実験結果・差分を自動記録する

### エージェント向けの編集ルール（Guardrails）

| パス | 権限 | 役割 |
|---|---|---|
| `src/features/` | ✅ **編集可** | 特徴量エンジニアリング（気象ラグ、季節性、入荷量推移など） |
| `src/models/` | ✅ **編集可** | 予測モデル（LightGBM, CatBoost, 時系列モデル、アンサンブル等） |
| `configs/` | ✅ **編集可** | ハイパーパラメータ・学習設定 |
| `eval/` | 🔒 **原則変更禁止** | 評価指標計算・Walk-Forward分割・リーク自動検知テスト |
| `data/raw/` | 🚫 **Git管理外** | 取得した生データ（再配布防止のため `.gitignore` 対象） |

> **Note:** エージェント向けの詳細な作業規約・コーディング規約・テスト手順は [`AGENTS.md`](./AGENTS.md) に定義します。

---

## 📊 Data Sources

すべて無料・スクレイピング不要の公式データソースを使用しています。

1. **東京都中央卸売市場 日報 / 東京都オープンデータカタログ**
   - 対象：青果・水産の品目別・産地別の取引価格（高値・中値・安値）および入荷量
   - 取得形式：公式CSV / 東京都オープンデータAPI
2. **Open-Meteo Historical & Forecast API**
   - 対象：主要産地の気温・降水量・日照時間などの気象実績および予報データ

※ 本リポジトリはデータの取得・整形コードのみを公開し、生データファイル本体は含みません。

---

## 📏 Evaluation Protocol

評価はすべて **Point-in-Time（予測時点で入手可能な情報のみ）** を前提とした Walk-Forward 検証で行います。

- **予測ターゲット（MVP）:** 主要品目の $t+7$ 日後（1週間後）および $t+14$ 日後の卸売中値（円/kg）
- **主要評価指標:**
  - **Primary:** `wMAPE`（Weighted Mean Absolute Percentage Error — 取引量・金額規模を考慮した誤差率）
  - **Secondary:** `RMSE`, `MAE`, `Pinball Loss`（分位点予測による上下振れリスク評価）
- **必須チェック（CI / 評価時自動実行）:**
  - **Look-ahead Bias Test:** 予測日 $t$ より未来の価格・気象データへの参照がないことを自動検証
  - **Baseline Beat Check:** ナイーブ予測（前年同週比 / 直近移動平均）に対する改善率を必ず出力

---

## 📁 Repository Structure

```text
tokyo-market-eval/
├── AGENTS.md                 # AIエージェント用の詳細開発規約・ループ手順
├── pyproject.toml            # 依存関係管理 (uv)
├── configs/                  # 実験設定・対象品目リスト (YAML)
├── docs/                     # 運用・推論ガイド (inference.md 等)
├── data/                     # .gitignore対象 (raw / processed / market.duckdb)
├── src/
│   ├── ingest/               # 市場日報CSV・Open-Meteo取得および正規化パイプライン
│   ├── features/             # 特徴量生成モジュール（探索領域）
│   ├── models/               # 学習・推論モジュール（探索領域）
│   ├── audit/                # 予測ログ保存・事後採点・原因監査（uv run audit）
│   └── predict.py            # 未来価格予測CLI（uv run predict）
├── eval/
│   ├── split.py              # Walk-Forward 時系列分割（保護領域）
│   ├── metrics.py            # wMAPE / RMSE / Pinball Loss 算出（保護領域）
│   ├── leak_check.py         # ルックアヘッドバイアス自動検知
│   └── run_eval.py           # 評価ハーネス・エントリポイント
├── experiments/
│   ├── scoreboard.md         # 実験ごとのOOSスコア推移表
│   └── logs/                 # 各実験のメトリクス・誤差分析JSON
└── tests/                    # パーサー・欠損処理・リーク防止のユニットテスト
```

---

## 🚀 Quick Start

パッケージ管理には [`uv`](https://github.com/astral-sh/uv) を使用します。

```bash
# 1. リポジトリのクローンと環境構築
git clone https://github.com/<your-username>/tokyo-market-eval.git
cd tokyo-market-eval
uv sync

# 2. 市場日報データと気象データの取得・DuckDB構築
uv run python -m src.ingest.fetch_market --start 2023-01-01
uv run python -m src.ingest.fetch_weather

# 3. ベースライン評価とリークチェックの実行
uv run python -m eval.run_eval --config configs/baseline.yaml

# 4. 最新日からの未来予測（+7d / +14d）を出力し予測ログを自動記録（詳細は docs/inference.md）
uv run predict --out data/processed/forecasts.csv

# 5. 次回DB更新後の事後採点・原因監査・プロセス/コード監査レポート生成（ledger.duckdb 連動）
uv run audit --refresh

# 6. ユニットテスト実行
uv run pytest
```

---

## 📈 Benchmark Scoreboard

| Run ID | Date | Model / Experiment | Horizon | wMAPE (↓) | RMSE (↓) | vs Baseline | Notes |
|---|---|---|---|---:|---:|---:|---|
| `exp-000` | 2026-12-21 | Naive (Last Week Same Day) | +7d | 9.66% | 77.0 | +0.00% | 基準ベースライン (Persistence) |
| `exp-000` | 2026-12-21 | Naive (Last Week Same Day) | +14d | 13.64% | 96.2 | +0.00% | 基準ベースライン (Persistence) |
| `exp-001` | 2026-12-21 | LightGBM (Price + Calendar) | +7d | 9.55% | 71.6 | -1.19% | 初期MLモデル (log-ratio, L1) |
| `exp-001` | 2026-12-21 | LightGBM (Price + Calendar) | +14d | 13.16% | 89.8 | -3.54% | 初期MLモデル (log-ratio, L1) |
| `exp-002` | 2026-12-21 | + Origin Weather Lag Features | +7d | 9.40% | 71.2 | -2.72% | 産地気象ラグ追加 (Open-Meteo) |
| `exp-002` | 2026-12-21 | + Origin Weather Lag Features | +14d | 12.98% | 90.3 | -4.83% | 産地気象ラグ追加 (Open-Meteo) |
| `exp-003` | 2026-12-21 | Category-Split LGBM + Ridge Ensemble | +7d | 9.24% | 70.1 | -4.38% | カテゴリ分離・取引金額加重・LGBM+Ridge・シュリンケージ |
| `exp-003` | 2026-12-21 | Category-Split LGBM + Ridge Ensemble | +14d | 12.80% | 87.9 | -6.17% | カテゴリ分離・取引金額加重・LGBM+Ridge・シュリンケージ |
| `exp-004` | 2026-12-21 | Category-Split LGBM + CatBoost + Ridge | +7d | 9.21% | 69.8 | -4.65% | CatBoost(Huber, one_hot)追加の3種アンサンブル |
| `exp-004` | 2026-12-21 | Category-Split LGBM + CatBoost + Ridge | +14d | 12.75% | 87.4 | -6.55% | CatBoost(Huber, one_hot)追加の3種アンサンブル |
| `exp-005` | 2026-12-21 | + Per-Item Volatility Scaling & Dynamic Shrinkage | +7d | 9.21% | 70.2 | -4.68% | 品目別MAD正規化ターゲット＋Empirical Bayes動的シュリンケージ |
| `exp-005` | 2026-12-21 | + Per-Item Volatility Scaling & Dynamic Shrinkage | +14d | 12.71% | 87.8 | -6.85% | 品目別MAD正規化ターゲット＋Empirical Bayes動的シュリンケージ |
| `exp-006` | 2026-12-21 | Category-Split LightGBMXT + CatBoost + Ridge | +7d | 9.19% | 70.2 | -4.88% | AutoGluon知見のLightGBMXT(extra_trees)採用＋MAD正規化・動的シュリンケージ |
| `exp-006` | 2026-12-21 | Category-Split LightGBMXT + CatBoost + Ridge | +14d | 12.68% | 87.9 | -7.07% | AutoGluon知見のLightGBMXT(extra_trees)採用＋MAD正規化・動的シュリンケージ |
| `exp-007` | 2026-12-21 | HPO-Tuned LightGBMXT + CatBoost + Ridge | +7d | 9.16% | 70.0 | -5.15% | HPO最適化(Ridge alpha=100, XT/CB正則化・深さ調整) |
| `exp-007` | 2026-12-21 | HPO-Tuned LightGBMXT + CatBoost + Ridge | +14d | 12.65% | 87.8 | -7.29% | HPO最適化(Ridge alpha=100, XT/CB正則化・深さ調整) |
| `exp-007-expanded` | 2026-12-21 | Expanded 29-Item Benchmark (17 Fresh + 12 Fish) | +7d | 10.32% | 1328.2 | -10.82% | 対象品目拡大(青果17+水産12)でのHPOモデル汎化検証 |
| `exp-007-expanded` | 2026-12-21 | Expanded 29-Item Benchmark (17 Fresh + 12 Fish) | +14d | 12.70% | 1379.6 | -11.90% | 対象品目拡大(青果17+水産12)でのHPOモデル汎化検証 |
| `exp-007-yearround` | 2026-12-23 | Year-Round 80-Item Benchmark (17 Fresh + 63 Fish) | +7d | 10.24% | 1084.8 | -11.70% | 通年取引品目(開市率>=90%, 同名異カテゴリかき・その他除外)80品目での汎化検証 |
| `exp-007-yearround` | 2026-12-23 | Year-Round 80-Item Benchmark (17 Fresh + 63 Fish) | +14d | 12.27% | 1116.7 | -12.71% | 通年取引品目(開市率>=90%, 同名異カテゴリかき・その他除外)80品目での汎化検証 |
| `exp-007-all` | 2026-12-23 | All Recurring 157-Item Benchmark (73 Fresh + 84 Fish) | +7d | 10.31% | 1084.7 | -11.30% | 非その他・開市60日以上の準全品目157品目(取引額99.99%網羅・季節品含む) |
| `exp-007-all` | 2026-12-23 | All Recurring 157-Item Benchmark (73 Fresh + 84 Fish) | +14d | 12.74% | 1115.9 | -15.91% | 非その他・開市60日以上の準全品目157品目(取引額99.99%網羅・季節品含む) |
| `exp-008-yearround` | 2026-12-25 | Year-Round 80-Item Category-Tuned Ensemble (Fresh Tri + Fish No-Ridge/No-Weather) | +7d | 10.24% | 1097.7 | -11.73% | 通年80品目: カテゴリ内取引額重み, 青果3種維持, 水産ridge=0＆w_*除外 |
| `exp-008-yearround` | 2026-12-25 | Year-Round 80-Item Category-Tuned Ensemble (Fresh Tri + Fish No-Ridge/No-Weather) | +14d | 12.23% | 1126.6 | -13.06% | 通年80品目: カテゴリ内取引額重み, 青果3種維持, 水産ridge=0＆w_*除外 |
| `exp-008-all` | 2026-12-25 | All 157-Item Category-Tuned LGBMXT+CatBoost (No Ridge, Fish No-Weather) | +7d | 10.26% | 1081.0 | -11.74% | 157品目: ridge=0, カテゴリ内取引額重み, 水産w_*除外, 青果CatBoost OHE=128 |
| `exp-008-all` | 2026-12-25 | All 157-Item Category-Tuned LGBMXT+CatBoost (No Ridge, Fish No-Weather) | +14d | 12.53% | 1112.0 | -17.30% | 157品目: ridge=0, カテゴリ内取引額重み, 水産w_*除外, 青果CatBoost OHE=128 |
| `exp-008` | 2026-12-25 | HPO Tri-Ensemble + Causal YoY-Fwd, New-Year Split & Short EMA/Open-SMA | +7d | 9.08% | 74.8 | -6.20% | 15品目: 前年同期間リターン(21日休眠マスク)・年末前後分離・短期EMA/開市SMA・比率クリップ |
| `exp-008` | 2026-12-25 | HPO Tri-Ensemble + Causal YoY-Fwd, New-Year Split & Short EMA/Open-SMA | +14d | 12.56% | 92.3 | -7.90% | 15品目: 前年同期間リターン(21日休眠マスク)・年末前後分離・短期EMA/開市SMA・比率クリップ |
| `exp-009-yearround` | 2026-12-25 | Year-Round 80-Item Category-Tuned + Causal YoY-Fwd & Short EMA/Open-SMA | +7d | 10.16% | 1100.9 | -12.42% | 通年80品目: exp-008-yearround＋前年同期間リターン(21日休眠マスク)・年末前後分離・短期EMA/開市SMA |
| `exp-009-yearround` | 2026-12-25 | Year-Round 80-Item Category-Tuned + Causal YoY-Fwd & Short EMA/Open-SMA | +14d | 12.16% | 1128.4 | -13.52% | 通年80品目: exp-008-yearround＋前年同期間リターン(21日休眠マスク)・年末前後分離・短期EMA/開市SMA |
| `exp-009-all` | 2026-12-25 | All 157-Item Category-Tuned + Causal YoY-Fwd & Short EMA/Open-SMA | +7d | 10.16% | 1080.7 | -12.55% | 157品目: exp-008-all＋前年同期間リターン(21日休眠マスク)・年末前後分離・短期EMA/開市SMA |
| `exp-009-all` | 2026-12-25 | All 157-Item Category-Tuned + Causal YoY-Fwd & Short EMA/Open-SMA | +14d | 12.46% | 1112.3 | -17.76% | 157品目: exp-008-all＋前年同期間リターン(21日休眠マスク)・年末前後分離・短期EMA/開市SMA |

---

## 🗺️ Roadmap

- [x] **Phase 1 (Data & Harness):** 市場日報CSVの自動取得・Forward Fill整形・DuckDB格納 + 固定評価ハーネス実装
- [x] **Phase 2 (Baseline & AI Loop):** ナイーブ予測・LightGBMベースライン構築、`AGENTS.md` 整備
- [x] **Phase 3 (Weather & Supply):** 産地マッピング＋Open-Meteo気象データ結合、産地加重気象ラグ特徴量の追加

---

## 📄 License & Attribution

- Code: [MIT License](LICENSE)
- Data Attribution: 本プロジェクトは東京都中央卸売市場のオープンデータ（[東京都オープンデータカタログサイト](https://portal.data.metro.tokyo.lg.jp/)）および [Open-Meteo](https://open-meteo.com/) のデータを利用しています。
