INSERT INTO users (id, display_name, device_id)
VALUES (
    '00000000-0000-4000-8000-000000000001',
    'Master',
    'local'
)
ON CONFLICT DO NOTHING;
