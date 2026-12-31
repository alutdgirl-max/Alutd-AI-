import os
import ssl
import socket
import asyncpg
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

pool: asyncpg.Pool | None = None

# RDS requires SSL but its certificate hostname doesn't match when asyncpg
# resolves the hostname — use a context that encrypts without verifying the cert.
_ssl_ctx = ssl.create_default_context()
_ssl_ctx.check_hostname = False
_ssl_ctx.verify_mode = ssl.CERT_NONE


def _resolve_ipv4(hostname: str) -> str:
    """Resolve hostname to its IPv4 address — avoids asyncpg IPv6 timeout on RDS."""
    try:
        results = socket.getaddrinfo(hostname, None, socket.AF_INET)
        return results[0][4][0]
    except Exception:
        return hostname


async def init_db() -> None:
    global pool
    host = _resolve_ipv4(os.getenv("DB_HOST", ""))
    pool = await asyncpg.create_pool(
        host=host,
        port=int(os.getenv("DB_PORT", 5432)),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        min_size=1,
        max_size=5,
        ssl=_ssl_ctx,
    )
    await _create_tables()
    print("Database connected and chatbot tables ready.")


async def close_db() -> None:
    global pool
    if pool:
        await pool.close()


def get_pool() -> asyncpg.Pool:
    if pool is None:
        raise RuntimeError("Database pool not initialized. Call init_db() first.")
    return pool


async def _create_tables() -> None:
    async with pool.acquire() as conn:
        # No pgcrypto / gen_random_uuid() — RDS users typically lack the
        # CREATE EXTENSION privilege. UUIDs for new conversations are
        # generated in Python (uuid.uuid4()) and passed as a parameter.
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS chatbot_ai_user_preferences (
                user_id            VARCHAR(100) PRIMARY KEY,
                profiling_complete BOOLEAN      DEFAULT FALSE,
                style_preferences  TEXT[]       DEFAULT '{}',
                preferred_colors   TEXT[]       DEFAULT '{}',
                budget_min         INTEGER      DEFAULT 0,
                budget_max         INTEGER      DEFAULT 9999,
                liked_product_ids  TEXT[]       DEFAULT '{}',
                created_at         TIMESTAMPTZ  DEFAULT NOW(),
                updated_at         TIMESTAMPTZ  DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chatbot_ai_interaction_history (
                id                      SERIAL       PRIMARY KEY,
                user_id                 VARCHAR(100) REFERENCES chatbot_ai_user_preferences(user_id),
                context                 TEXT,
                query                   TEXT,
                recommended_product_ids TEXT[]       DEFAULT '{}',
                created_at              TIMESTAMPTZ  DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chatbot_seller_conversations (
                id          UUID         PRIMARY KEY,
                user_id     VARCHAR(100) NOT NULL,
                title       TEXT,
                listing_id  VARCHAR(100),
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_seller_conv_user_updated
                ON chatbot_seller_conversations (user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS chatbot_seller_messages (
                id              BIGSERIAL    PRIMARY KEY,
                conversation_id UUID         NOT NULL
                                  REFERENCES chatbot_seller_conversations(id)
                                  ON DELETE CASCADE,
                role            VARCHAR(20)  NOT NULL,
                content         TEXT,
                ui_json         JSONB,
                tool_calls_json JSONB,
                created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_seller_msg_conv_created
                ON chatbot_seller_messages (conversation_id, created_at);

            CREATE TABLE IF NOT EXISTS chatbot_buyer_conversations (
                id          UUID         PRIMARY KEY,
                user_id     VARCHAR(100) NOT NULL,
                title       TEXT,
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_buyer_conv_user_updated
                ON chatbot_buyer_conversations (user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS chatbot_buyer_messages (
                id              BIGSERIAL    PRIMARY KEY,
                conversation_id UUID         NOT NULL
                                  REFERENCES chatbot_buyer_conversations(id)
                                  ON DELETE CASCADE,
                role            VARCHAR(20)  NOT NULL,
                content         TEXT,
                products_json   JSONB,
                created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_buyer_msg_conv_created
                ON chatbot_buyer_messages (conversation_id, created_at);

            CREATE TABLE IF NOT EXISTS chatbot_tryon_history (
                id          UUID         PRIMARY KEY,
                user_id     VARCHAR(100) NOT NULL,
                product_id  VARCHAR(100),
                image_url   TEXT         NOT NULL,
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_tryon_history_user
                ON chatbot_tryon_history (user_id, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_tryon_history_product
                ON chatbot_tryon_history (user_id, product_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS chatbot_user_memory (
                user_id            VARCHAR(100) PRIMARY KEY,
                interests          TEXT[]       NOT NULL DEFAULT '{}',
                disliked           TEXT[]       NOT NULL DEFAULT '{}',
                favorite_colors    TEXT[]       NOT NULL DEFAULT '{}',
                favorite_brands    TEXT[]       NOT NULL DEFAULT '{}',
                favorite_styles    TEXT[]       NOT NULL DEFAULT '{}',
                occasions          TEXT[]       NOT NULL DEFAULT '{}',
                price_min          NUMERIC      DEFAULT NULL,
                price_max          NUMERIC      DEFAULT NULL,
                last_searched      TEXT         DEFAULT NULL,
                interaction_count  INTEGER      NOT NULL DEFAULT 0,
                created_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chatbot_notifications (
                id          UUID         PRIMARY KEY,
                user_id     VARCHAR(100) NOT NULL,
                category    VARCHAR(40)  NOT NULL,
                title       TEXT         NOT NULL,
                body        TEXT         NOT NULL,
                deeplink    TEXT,
                is_read     BOOLEAN      NOT NULL DEFAULT FALSE,
                is_sent     BOOLEAN      NOT NULL DEFAULT FALSE,
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_notifications_user
                ON chatbot_notifications (user_id, created_at DESC);

            -- Visual-search index: one row per product, holding the ResNet50
            -- fingerprint (2048 float32s packed as bytes ≈ 8 KB). Kept in sync
            -- with the Listing table by sync_visual_index.py; loaded into an
            -- in-memory KNN at API startup. Replaces the old .pkl files.
            CREATE TABLE IF NOT EXISTS chatbot_visual_index (
                product_id  VARCHAR(100) PRIMARY KEY,
                image_url   TEXT         NOT NULL,
                embedding   BYTEA        NOT NULL,
                indexed_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chatbot_video_prompts (
                id          VARCHAR(100) PRIMARY KEY,
                name        TEXT         NOT NULL,
                description TEXT,
                prompt      TEXT         NOT NULL,
                sort_order  INTEGER      NOT NULL DEFAULT 0,
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chatbot_looks (
                id          VARCHAR(100) PRIMARY KEY,
                title       TEXT         NOT NULL,
                description TEXT,
                prompt      TEXT         NOT NULL,
                image_url   TEXT,
                sort_order  INTEGER      NOT NULL DEFAULT 0,
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chatbot_buyer_prompts (
                id          VARCHAR(100) PRIMARY KEY,
                category    TEXT         NOT NULL,
                title       TEXT         NOT NULL,
                prompt      TEXT         NOT NULL,
                image_url   TEXT,
                sort_order  INTEGER      NOT NULL DEFAULT 0,
                created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );
        """)
