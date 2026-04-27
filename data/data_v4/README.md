# FoodAtlas Data Bundle — v4.0

Version-controlled snapshot of the FoodAtlas knowledge graph as parquet
files. Released under the Apache-2.0 license.

See `SUMMARY.md` for a short release blurb and `CHANGELOG.md` for
the full KG-level diff against the previous release.

Source KGC run: `20260419T015610Z`
Release date:   `2026-04-21`

## Loading

Use any parquet-aware tool (pandas, polars, DuckDB, Spark). The
FoodAtlas API loads these into PostgreSQL via `backend/db/main.py load`.
