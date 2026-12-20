-- Enable pgvector on first boot. Idempotent if the container is re-initialized.
CREATE EXTENSION IF NOT EXISTS vector;
