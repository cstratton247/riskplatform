-- 004_serving_results.sql
-- Precomputed results for the read-only API. Batch jobs write here; requests only read.
create schema if not exists serve;

create table serve.result (
    key        text        primary key,                 -- e.g. 'model_comparison', 'signal_latest'
    payload    jsonb       not null,
    created_at timestamptz not null default now(),
    git_sha    text,
    run_id     bigint      references ops.pipeline_run (run_id)
);
