# AGENTS.md — AI-Driven Development Protocol for `tokyo-market-eval`

This repository separates the **immutable evaluation harness** from the **mutable exploration space** so humans and AI agents can iterate safely, rapidly, and reproducibly on Tokyo Central Wholesale Market price forecasting.

## 1. Path Guardrails

| Path | Permission | Responsibility |
|---|---|---|
| `src/features/` | Editable | Feature engineering (price lags, rolling stats, calendar, volume, origin weather) |
| `src/models/` | Editable | Forecasting models (baselines, LightGBM, CatBoost, ensembles, quantile models) |
| `configs/` | Editable | Experiment definitions, hyperparameters, target item lists |
| `tests/` | Editable (add tests) | Unit tests for parsers, features, metrics, splits, and leak detection |
| `eval/` | **PROTECTED (do not edit)** | Walk-Forward split, metrics, leak checks, harness entry point |
| `experiments/scoreboard.md` | Harness-managed | Updated automatically via `--record` |
| `data/raw/`, `data/processed/`, `data/*.duckdb` | Git-ignored | Downloaded official CSVs, Open-Meteo caches, DuckDB database |

Never weaken, bypass, or modify `eval/` to improve a score. If a bug is suspected in `eval/`, stop and report it for human review.

## 2. The 4-Step Improvement Loop

1. **Hypothesize**
   - Inspect `experiments/scoreboard.md` and the latest JSON log under `experiments/logs/`.
   - Review per-item and per-fold error breakdowns (`wMAPE`, `RMSE`, `Pinball Loss`, `vs_baseline_pct`) to formulate one concrete, testable hypothesis.
2. **Implement**
   - Make a minimal, focused change in `src/features/`, `src/models/`, and/or a new config in `configs/`.
   - Assign a unique `run_id` (e.g., `exp-003`).
3. **Evaluate**
   - Run the fixed harness and tests:
     ```bash
     uv run eval --config configs/<experiment>.yaml
     uv run pytest
     uv run ruff check src eval tests
     ```
   - All automated leak checks MUST pass before comparing metrics.
4. **Decide & Log**
   - Adopt and record the experiment **only if** leak checks pass and primary `wMAPE` improves over the current best for the target horizon:
     ```bash
     uv run eval --config configs/<experiment>.yaml --record
     ```
   - Discard or revert changes that regress primary `wMAPE` without clear justification.
   - When an experiment sets a new best primary `wMAPE`, promote its config to `configs/production.yaml` (and `configs/production_expanded.yaml` when applicable) while keeping `run_id` intact for traceability.
   - Commit and merge accepted changes following the mandatory **GitHub Issue → PR → Merge** workflow in Section 5.

## 3. Strict Point-in-Time (Causality) Rules

Every feature and model MUST only use information available at or before forecast origin date `t`:

- **No future shifts:** Never use `shift(-k)` or negative lags in `src/features/`.
- **No centered windows:** Never use `rolling(..., center=True)`.
- **No global statistics:** Do not compute scalers, imputers, target encodings, item dictionaries, or origin weights across the full dataset. Fit transformers inside each Walk-Forward fold (training split only) or compute rolling/expanding statistics strictly up to `t`.
- **Target embargo:** For forecast horizon `h` days, training rows must satisfy `origin_date + h <= test_start` (enforced by `eval/split.py` and verified by `eval/leak_check.py`).
- **Real targets only:** Evaluation targets are actual market-open observations (`observed_mid_price IS NOT NULL`), never forward-filled values.
- **Data perturbation check:** `eval/leak_check.py` aggressively perturbs all rows after a cutoff date `cutoff_date` across market, weather, and origin tables and verifies that features on `date <= cutoff_date` remain bitwise/numerically identical.

## 4. Coding Conventions

- Python 3.11+ with type annotations.
- Deterministic execution: fix random seeds (default `42`).
- Prefer vectorized DuckDB SQL and pandas/NumPy operations over Python loops.
- Keep `ruff check src eval tests` and `pytest` passing on every change.
- Never commit raw data (`data/`), secrets, or generated database files.
- **File size limit (anti-god-class):** `src/` および `tests/` 配下の Python ファイルは **1ファイル最大 300 行以内**（空行・コメントを含む総行数）とする。
- **Single responsibility:** 1クラス・1モジュールは単一責任を守り、責務が増えた場合は機能単位（例: raw取り込み、パネル構築、特徴量、モデル、CLI）へモジュール分割する。
- **Automated enforcement:** `tests/test_code_quality.py` により `uv run pytest` 実行時に行数上限を自動検証する（`eval/` は保護領域のため対象外）。

## 5. Git & Commit Rules

- **GitHub Issue → PR → Merge Workflow (Mandatory):**
  - すべての変更は GitHub Issue を起票し、作業ブランチで実装したうえで Pull Request（PR）を作成し、`main` へマージすること。`main` への直接 push は禁止である。
  - AIエージェントがコードを変更する場合は、以下の工程を最後まで完了すること：
    1. GitHub Issue の起票（目的・受け入れ条件を明記）
    2. 作業ブランチの作成とアトミックコミット
    3. 検証コマンド（`uv run pytest`、`uv run ruff check src eval tests`、必要に応じて `uv run eval`）の実行・通過確認
    4. PR の作成（Issue 番号との紐付けは PR 本文に `Closes #<number>` として記載）
    5. PR のマージおよびローカル `main` ブランチの同期
- **Atomic Commits:**
  - 1コミット1論理変更を徹底する。複数の無関係な変更や機能追加とリファクタリングを同一コミットに混在させないこと。
- **Conventional Commits (Strict Format):**
  - ヘッダーは `<type>(<scope>): <subject>` または `<type>: <subject>` とする。
  - **本文は省略不可（必須）:** ヘッダーの後に空行を1行入れ、変更内容と理由を簡潔に記述する。
  - **フッターは省略必須:** `Closes #...`、`Refs #...`、`BREAKING CHANGE:`、`Co-authored-by:`、`Signed-off-by:` などのフッターをコミットメッセージに一切含めない。Issue との紐付けは PR 本文で行う。
- **Language & Style:**
  - コミットメッセージ（ヘッダー・本文）、GitHub Issue、PR はすべて**日本語**で記述する。
  - 文体は**常体（だ・である調）**で統一し、敬体（です・ます調）は使用しない。
- **Valid Commit Example:**
  ```text
  feat(features): 産地加重の気象ラグ特徴量を追加

  直近28日の産地取引構成比に基づきOpen-Meteoの日次気象指標を加重集計する。
  予測時点t以前のデータのみを参照し、リーク検査を通過する形で実装した。
  ```
