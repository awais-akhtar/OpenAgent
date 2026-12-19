"""Schema for production runtime records."""

PRODUCTION_SCHEMA = """
                CREATE TABLE IF NOT EXISTS production_policy_rules (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    effect TEXT NOT NULL,
                    conditions_json TEXT NOT NULL DEFAULT '{}',
                    priority INTEGER NOT NULL DEFAULT 100,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_production_policy_scope
                    ON production_policy_rules(project, scope, priority);

                CREATE TABLE IF NOT EXISTS production_queue_jobs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    queue TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'queued',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    next_run_at TEXT NOT NULL DEFAULT '',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_production_queue_due
                    ON production_queue_jobs(queue, status, next_run_at, created_at);

                CREATE TABLE IF NOT EXISTS production_audit_anchors (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    from_event_id TEXT NOT NULL,
                    to_event_id TEXT NOT NULL,
                    event_count INTEGER NOT NULL,
                    merkle_root TEXT NOT NULL,
                    previous_anchor_hash TEXT NOT NULL,
                    anchor_hash TEXT NOT NULL,
                    storage_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_vector_indexes (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    name TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    metric TEXT NOT NULL DEFAULT 'cosine',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_vector_records (
                    id TEXT PRIMARY KEY,
                    index_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    external_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    magnitude REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    tombstoned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(index_id) REFERENCES production_vector_indexes(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_production_vectors_index_namespace
                    ON production_vector_records(index_id, namespace, tombstoned);

                CREATE TABLE IF NOT EXISTS production_connector_adapters (
                    id TEXT PRIMARY KEY,
                    platform TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    endpoint_url TEXT NOT NULL DEFAULT '',
                    poll_interval_seconds INTEGER NOT NULL DEFAULT 300,
                    credentials_ref TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_connector_poll_runs (
                    id TEXT PRIMARY KEY,
                    adapter_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    status TEXT NOT NULL,
                    imported_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_crypto_envelopes (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    label TEXT NOT NULL,
                    recipients_json TEXT NOT NULL DEFAULT '[]',
                    envelope_json TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_hardware_keys (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    name TEXT NOT NULL,
                    key_type TEXT NOT NULL,
                    public_key TEXT NOT NULL,
                    enclave_hint TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_automation_runs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    runtime TEXT NOT NULL,
                    status TEXT NOT NULL,
                    actions_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_app_packages (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    app_type TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    package_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_agent_marketplace (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    author TEXT NOT NULL DEFAULT '',
                    manifest_json TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'available',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_gpu_profiles (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_finetune_jobs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    dataset_ref TEXT NOT NULL,
                    hyperparameters_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL,
                    artifact_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_proactive_jobs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    name TEXT NOT NULL,
                    query TEXT NOT NULL,
                    cadence_seconds INTEGER NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run_at TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_proactive_runs (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    insight_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_federated_rounds (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    participant_count INTEGER NOT NULL,
                    aggregate_json TEXT NOT NULL,
                    privacy_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_sync_devices (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    name TEXT NOT NULL,
                    public_key TEXT NOT NULL,
                    trust_level TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_sync_bundles (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    from_device_id TEXT NOT NULL,
                    to_device_id TEXT NOT NULL,
                    envelope_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_sdk_packages (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    language TEXT NOT NULL,
                    version TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS production_sandbox_runs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    plugin_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
"""
