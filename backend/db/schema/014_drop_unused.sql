DO $$
DECLARE
    dev_id UUID;
    dev_has_data BOOLEAN;
    t TEXT;
    found_rows BOOLEAN;
BEGIN
    SELECT id INTO dev_id FROM users WHERE device_id = 'dev-local' FOR UPDATE;
    IF dev_id IS NULL THEN
        RETURN;
    END IF;
    SELECT EXISTS (SELECT 1 FROM chat_sessions WHERE user_id = dev_id)
        OR EXISTS (SELECT 1 FROM conversation_turns WHERE user_id = dev_id)
        OR EXISTS (SELECT 1 FROM conversation_summaries WHERE user_id = dev_id)
        OR EXISTS (SELECT 1 FROM knowledge_facts WHERE user_id = dev_id)
    INTO dev_has_data;
    FOREACH t IN ARRAY ARRAY[
        'wallet_items', 'diary_entries', 'media_assets',
        'system_logs', 'usage_patterns', 'short_term_turns'
    ] LOOP
        IF NOT dev_has_data AND to_regclass('public.' || t) IS NOT NULL THEN
            EXECUTE format('SELECT EXISTS (SELECT 1 FROM public.%I WHERE user_id = $1)', t)
                INTO found_rows USING dev_id;
            dev_has_data := found_rows;
        END IF;
    END LOOP;
    IF NOT dev_has_data AND to_regclass('public.growth_stats') IS NOT NULL THEN
        PERFORM 1 FROM growth_stats WHERE user_id = dev_id FOR UPDATE;
        SELECT EXISTS (
            SELECT 1 FROM growth_stats
            WHERE user_id = dev_id
              AND (intimacy <> 0 OR level <> 1
                   OR unlocked_features <> '[]'::jsonb OR hidden_stats <> '{}'::jsonb)
        ) INTO dev_has_data;
    END IF;
    IF NOT dev_has_data THEN
        DELETE FROM users WHERE id = dev_id;
    ELSIF NOT EXISTS (SELECT 1 FROM users WHERE device_id = 'local') THEN
        UPDATE users SET device_id = 'local', updated_at = now() WHERE id = dev_id;
    END IF;
END $$;

DO $$
DECLARE
    t TEXT;
    has_rows BOOLEAN;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'growth_stats', 'wallet_items', 'diary_entries', 'media_assets',
        'system_logs', 'usage_patterns', 'short_term_turns'
    ] LOOP
        IF to_regclass('public.' || t) IS NULL THEN
            CONTINUE;
        END IF;
        EXECUTE format('LOCK TABLE public.%I IN ACCESS EXCLUSIVE MODE', t);
        EXECUTE format('SELECT EXISTS (SELECT 1 FROM public.%I)', t) INTO has_rows;
        IF has_rows THEN
            RAISE WARNING '% 테이블에 데이터가 있어 삭제하지 않음', t;
            CONTINUE;
        END IF;
        IF t = 'short_term_turns' THEN
            ALTER TABLE conversation_turns DROP COLUMN IF EXISTS short_term_id;
        END IF;
        EXECUTE format('DROP TABLE public.%I', t);
    END LOOP;
END $$;

DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_type WHERE typname = 'embedding_vec' AND typtype = 'd')
       AND NOT EXISTS (
           SELECT 1 FROM pg_attribute a
           JOIN pg_type ty ON ty.oid = a.atttypid
           WHERE ty.typname = 'embedding_vec' AND NOT a.attisdropped
       ) THEN
        DROP DOMAIN embedding_vec;
    END IF;
END $$;
