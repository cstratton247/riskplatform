# Commercialization constraints (working notes, not legal advice)

Status: the platform is a research build. A paid website changes what is allowed, so this file records
what must change first. Items marked VERIFY were not confirmed against primary sources.

## 1. Price data: blocker for a paid product

- Development prices come from Yahoo Finance through the `yfinance` library. The library's own README says
  it is for research and education and that Yahoo's API is intended for personal use only.
- A vendor comparison page states that Yahoo's API terms bar using the APIs to earn income without
  Yahoo's written permission. That is a secondary source. VERIFY against Yahoo's current terms.
- Consequence: do not charge for anything derived from Yahoo data until prices come from a licensed
  provider. The `DataSource` interface (`ingest/base.py`) and `ref.data_source` / `source_id` columns exist
  for exactly this swap, so models and the database schema do not change; only an adapter is added and
  history is reloaded.
- Index licensing is a separate question: ^GSPC and ^VIX are owned by S&P Dow Jones Indices and Cboe.
  Whether a derived forecast needs an index licence, and which vendor plans cover index levels, are
  VERIFY items for the vendor and counsel.
- Vendor shortlist to evaluate (licence scope for display/derived use, index coverage, history back to
  2004, adjusted prices, price): to be filled in.

## 2. Macro data (FRED / ALFRED)

- FRED terms allow building an app on a subset of data through the free API, but redistributing a third
  party's copyrighted series for commercial use needs the owner's written permission, and each series
  carries its own copyright notice.
- The six series used (DFF, DGS10, DGS2, T10Y2Y, UNRATE, CPIAUCSL): copyright status per series is
  VERIFY on each FRED series page. Do not assume.
- Note the product publishes forecasts, not these series; whether that counts as redistribution is a
  VERIFY item for counsel.

## 3. Regulatory and liability (VERIFY with a lawyer before launch)

- Selling risk signals or forecasts to the public may fall under investment-adviser or publisher rules
  depending on jurisdiction and how it is presented. This needs professional advice, not a guess.
- Minimum product hygiene regardless: clear "not investment advice" language, the model's measured
  limitations shown beside every signal (calibration, regime skill), and no performance claims that the
  frozen holdout does not support.

## 4. Engineering work for later (not blockers today)

Already aligned: offline compute, precomputed results served through a read-only API, no model code in
the request path, source provenance on every row, reproducible freeze manifest.

Still to build: authentication and API keys, billing and entitlements, rate limiting, hosted managed
database with backups, secrets management, monitoring and alerting, a daily scheduled pipeline, drift
monitoring, a status page, and terms of service / privacy policy.

## 5. Order of operations

1. Finish the research build (current work).
2. Choose and contract a licensed price provider; add an adapter; reload history; rerun everything and
   regenerate results (the numbers will move slightly; the freeze must be redone).
3. Legal review of data terms and product framing.
4. Build the commercial layer in section 4.
