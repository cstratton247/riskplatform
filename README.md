# riskplatform

Financial risk & predictive analytics platform. See `docs/milestone1_spec.md` for the
target definition, data dictionary, validation method, and leakage controls.

## Quickstart
```bash
cp .env.example .env          # edit the password
docker compose up -d          # starts Postgres and runs migrations/ on first init
pip install -e ".[dev]"
pytest
```
To re-run migrations from scratch: `docker compose down -v && docker compose up -d`.

## Layout
- `migrations/`  SQL schema and seed data (run in filename order)
- `src/riskplatform/`  library code; API and UI are thin layers over it
- `config/config.yaml`  all tunable parameters
- `tests/`  unit and leakage tests
- `docs/`  specification, model development document, validation report

## Loading data
```bash
riskplatform init-calendar            # one-time: NYSE trading days into ref.trading_day
riskplatform load-prices              # full-history refresh of all configured tickers
riskplatform load-prices --tickers ^GSPC SPY
riskplatform load-macro               # needs FRED_API_KEY in .env
riskplatform build-labels             # target labels into ml.label
riskplatform build-features           # features into feat.feature_value
riskplatform walk-forward             # full model ladder over purged walk-forward folds (a few minutes)
riskplatform compare                  # fold-averaged table + significance tests from stored predictions
riskplatform overlay                  # decision-level backtest vs buy-and-hold / EWMA / VIX rules
riskplatform risk                     # VaR/ES backtests (Kupiec, Christoffersen, Basel) + stress tests
riskplatform doctor                   # where do the database settings come from? does the connection work?
riskplatform report                   # generate model development + validation documents (docs/generated/)
riskplatform freeze                   # record the frozen design (then commit freeze/)
riskplatform holdout --check          # verify the freeze without touching the holdout
riskplatform holdout                  # evaluate the 2024+ holdout ONCE
# sensitivity: riskplatform build-labels --quantile 0.90 && riskplatform walk-forward --quantile 0.90 && riskplatform compare --quantile 0.90
```
Each run records itself in `ops.pipeline_run` and every data-quality result in
`ops.dq_check_result`. A ticker with a blocking (error) check is not written; the run
exits non-zero.

## Serving
```bash
pip install -e ".[api]"
riskplatform report --publish         # store results in serve.result (needs migration 004)
riskplatform score                    # production signal (after the holdout has been evaluated)
riskplatform serve                    # http://127.0.0.1:8000/docs
```
Endpoints: `/health`, `/v1/signal/latest`, `/v1/models`, `/v1/predictions`, `/v1/features/latest`, `/v1/results[/{key}]`.
Every response carries `X-Process-Time-ms`. The API only reads precomputed rows.

## One-command stack (Docker)
```bash
cp .env.example .env                   # set a password and your FRED_API_KEY
docker compose up -d --build           # database + API (:8000) + dashboard (:8501)
docker compose run --rm cli pipeline   # load data, build features, run models, publish results (add --quick to skip the robustness run)
```
Open http://localhost:8501. The API serves precomputed results only; `freeze` and `holdout` need git history,
so run them on the host (`riskplatform freeze`, `riskplatform holdout --check`).

## Migrations and tests
```bash
riskplatform migrate --dry-run         # what would run?
riskplatform migrate                   # apply pending migrations (checksummed, recorded in ops.schema_migration)
riskplatform migrate --baseline        # ONE-TIME for a database built by hand: record files as applied, run nothing
pytest                                 # fast unit tests
RISKPLATFORM_TEST_DATABASE_URL=postgresql+psycopg://risk:PASSWORD@localhost:5433/riskplatform pytest tests/test_integration_db.py
```
The integration tests create and drop their own scratch database; your data is never touched. CI (`.github/workflows/ci.yml`) runs everything against a PostgreSQL service.
