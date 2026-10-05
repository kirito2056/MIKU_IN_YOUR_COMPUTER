CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    display_name    TEXT NOT NULL DEFAULT 'Master',
    device_id       TEXT UNIQUE,
    locale          TEXT NOT NULL DEFAULT 'ko',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE users IS '로컬 단일 사용자 프로필 (device_id = MAC/UUID)';
