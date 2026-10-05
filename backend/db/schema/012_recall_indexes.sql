DROP INDEX IF EXISTS conversation_turns_embedding_hnsw_idx;
DROP INDEX IF EXISTS knowledge_facts_embedding_hnsw_idx;

CREATE INDEX IF NOT EXISTS conversation_turns_user_embedding_hnsw_idx
    ON conversation_turns
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE speaker = 'user' AND embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS knowledge_facts_active_embedding_hnsw_idx
    ON knowledge_facts
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE is_active AND embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_conversation_summaries_session
    ON conversation_summaries (session_id);

CREATE INDEX IF NOT EXISTS idx_knowledge_facts_source_turn
    ON knowledge_facts (source_turn_id);
