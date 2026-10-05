CREATE INDEX IF NOT EXISTS conversation_summaries_embedding_hnsw_idx
    ON conversation_summaries
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE embedding IS NOT NULL;
