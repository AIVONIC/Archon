# Archon Postgres: pgvector + psql_bm25s

The database image Archon runs on (`aivonic/archon-postgres-bm25:pg17`, container
`archon-postgres` on the shared VPS). It is `pgvector/pgvector:pg17` plus the BM25
extension `psql_bm25s`, compiled from source, so one database does BM25 (sparse),
pgvector (dense) and RRF fusion.

## What is here

| path | what |
|---|---|
| `Dockerfile.pg17` | the image in production |
| `Dockerfile.pg16` | the same on PG16 (not used in production) |
| `init/010-extensions.sh` | creates `vector`, `pg_trgm`, `psql_bm25s`, `pgcrypto` on a NEW database only |
| `psql_bm25s/` | unmodified snapshot of upstream, see `UPSTREAM.md` |

## Build

From this directory (the Dockerfiles `COPY psql_bm25s/` and `init/`):

    docker build -f Dockerfile.pg17 -t aivonic/archon-postgres-bm25:pg17 .

Build on a machine that is not serving production: the compile is CPU heavy. To ship it,
push it to the registry on the shared VPS (`127.0.0.1:5000`) and recreate the container
under a temporary name first (never stop-and-replace a live database).

## Running notes

- The init script only runs on an empty data directory. An existing database gets a newer
  extension with `ALTER EXTENSION psql_bm25s UPDATE;`, after a backup.
- Concurrent writers to a BM25-indexed table can deadlock inside the extension (lock upgrade
  during index maintenance). Archon serialises its own writes to `archon_crawled_pages` and
  `archon_code_examples` (`python/src/server/services/storage/postgres_backend.py`,
  `fetch_write`). Anything else that writes to those tables must do the same.
