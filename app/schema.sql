



CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS app;
CREATE SCHEMA IF NOT EXISTS vec;

CREATE TABLE IF NOT EXISTS app.dialogs (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS app.requests (
    id TEXT PRIMARY KEY,
    dialog_id TEXT NOT NULL REFERENCES app.dialogs(id),
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    status_reason TEXT,
    config_name TEXT NOT NULL,
    config_version TEXT NOT NULL,
    idempotency_key TEXT,
    user_text TEXT NOT NULL,
    answer TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    ttft_ms DOUBLE PRECISION,
    total_ms DOUBLE PRECISION,
    llm_calls INT DEFAULT 0,
    tool_calls INT DEFAULT 0,
    retries INT DEFAULT 0,
    tokens_in INT DEFAULT 0,
    tokens_out INT DEFAULT 0,
    cost_usd DOUBLE PRECISION DEFAULT 0
);

CREATE UNIQUE INDEX IF NOT EXISTS one_running_per_dialog ON app.requests (dialog_id) WHERE status = 'running';
CREATE UNIQUE INDEX IF NOT EXISTS request_idem ON app.requests (dialog_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS app.messages (
    id BIGSERIAL PRIMARY KEY,
    dialog_id TEXT NOT NULL REFERENCES app.dialogs(id),
    request_id TEXT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    complete BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS app.memory_facts (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    value TEXT NOT NULL,
    version INT NOT NULL DEFAULT 1,
    deleted BOOLEAN NOT NULL DEFAULT false,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (namespace, user_id, memory_key)
);

CREATE TABLE IF NOT EXISTS app.proposals (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    dialog_id TEXT NOT NULL,
    request_id TEXT,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    ticket JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS app.confirmations (
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    proposal_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    result JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, user_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS app.tool_calls (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    name TEXT NOT NULL,
    arguments JSONB,
    status TEXT NOT NULL,
    result JSONB,
    duration_ms DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS app.llm_calls (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT,
    purpose TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT,
    params JSONB,
    attempt INT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    tokens_in INT,
    tokens_out INT,
    tokens_estimated BOOLEAN DEFAULT false,
    ttft_ms DOUBLE PRECISION,
    duration_ms DOUBLE PRECISION,
    cost_usd DOUBLE PRECISION,
    context_snapshot JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS app.spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    parent_id TEXT,
    request_id TEXT,
    name TEXT NOT NULL,
    attributes JSONB,
    status TEXT,
    start_time TIMESTAMPTZ NOT NULL,
    end_time TIMESTAMPTZ,
    duration_ms DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS spans_request ON app.spans (request_id);

CREATE TABLE IF NOT EXISTS app.faults (
    namespace TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY (namespace, name)
);

CREATE TABLE IF NOT EXISTS app.documents (
    document_id TEXT NOT NULL,
    version INT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    scope TEXT NOT NULL,
    tenant_id TEXT,
    status TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY (document_id, version)
);

CREATE TABLE IF NOT EXISTS vec.kb_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    version INT NOT NULL,
    chunk_no INT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    scope TEXT NOT NULL,
    tenant_id TEXT,
    active BOOLEAN NOT NULL,
    source_kind TEXT NOT NULL,
    index_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('russian', title || ' ' || text)) STORED
);

CREATE TABLE IF NOT EXISTS vec.memory_index (
    fact_id TEXT NOT NULL,
    version INT NOT NULL,
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    PRIMARY KEY (fact_id, version)
);
