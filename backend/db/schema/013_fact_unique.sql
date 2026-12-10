UPDATE knowledge_facts AS f
SET is_active = false, deprecated_at = now(), updated_at = now()
FROM (
    SELECT id, row_number() OVER (
        PARTITION BY user_id, subject, predicate, object
        ORDER BY (embedding IS NOT NULL) DESC, created_at DESC, id DESC
    ) AS rn
    FROM knowledge_facts
    WHERE is_active
) d
WHERE f.id = d.id AND d.rn > 1;

CREATE UNIQUE INDEX IF NOT EXISTS knowledge_facts_active_spo_uniq
    ON knowledge_facts (user_id, subject, predicate, object)
    WHERE is_active;
