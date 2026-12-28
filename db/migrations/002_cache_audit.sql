-- Day 5: permission-scoped answer cache, data version, richer audit log.
-- Idempotent: safe to run any number of times.

-- A counter bumped on ANY change to documents, chunks or permissions.
-- It is part of every cache key, so a revoked permission or an edited
-- document can never be answered from a stale cache entry (T3 + T6).
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value BIGINT NOT NULL
);
INSERT INTO meta(key, value) VALUES ('data_version', 1) ON CONFLICT DO NOTHING;

CREATE OR REPLACE FUNCTION bump_data_version() RETURNS trigger AS $$
BEGIN
    UPDATE meta SET value = value + 1 WHERE key = 'data_version';
    RETURN NULL;
END
$$ LANGUAGE plpgsql;

DO $$
DECLARE t TEXT;
BEGIN
    FOREACH t IN ARRAY ARRAY['users', 'user_groups', 'documents', 'chunks', 'doc_acl'] LOOP
        EXECUTE format('DROP TRIGGER IF EXISTS bump_version ON %I', t);
        EXECUTE format('CREATE TRIGGER bump_version AFTER INSERT OR UPDATE OR DELETE ON %I '
                       'FOR EACH STATEMENT EXECUTE FUNCTION bump_data_version()', t);
        EXECUTE format('DROP TRIGGER IF EXISTS bump_version_truncate ON %I', t);
        EXECUTE format('CREATE TRIGGER bump_version_truncate AFTER TRUNCATE ON %I '
                       'FOR EACH STATEMENT EXECUTE FUNCTION bump_data_version()', t);
    END LOOP;
END
$$;

-- Final, already-verified responses only.
CREATE TABLE IF NOT EXISTS answer_cache (
    key        TEXT PRIMARY KEY,   -- sha256(question + permission_hash + data_version)
    response   JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS cache_hit BOOLEAN NOT NULL DEFAULT false;
-- Internal only, never returned to the user (T7).
ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS refusal_reason TEXT;
