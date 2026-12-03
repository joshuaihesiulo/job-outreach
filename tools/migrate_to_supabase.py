"""Copy the local SQLite database into Supabase Postgres (one-off, all-or-nothing).

Usage:  python tools/migrate_to_supabase.py [--sqlite data/jobs.db] [--replace] [--check]
  --check    only connect, create the schema and print row counts on both sides; copies nothing
  --replace  empty the Supabase tables first (otherwise refuses if Supabase already has jobs)

.env variables: SUPABASE_DB_URL (required; Supabase "Session pooler" connection URI).
Files: reads the SQLite file; never modifies or deletes it (delete it yourself once verified).
Output: one line per table "table: sqlite N -> supabase M"; exit 1 if any count differs.
The whole copy runs in one transaction, so a dropped connection leaves Supabase unchanged.
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from tools import db  # noqa: E402

# Parents before children so foreign keys hold during the copy.
TABLES = ["jobs", "job_scores", "contacts", "outbox", "company_cooldowns",
          "model_calls", "run_metrics", "duplicates"]


def _counts(pg, lite) -> list[tuple[str, int, int]]:
    out = []
    for t in TABLES:
        n_lite = lite.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        n_pg = pg.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        out.append((t, n_lite, n_pg))
    return out


def copy_all(pg_raw, lite: sqlite3.Connection, replace: bool) -> None:
    with pg_raw.cursor() as cur:
        # Supabase's role default statement_timeout cancels a bulk COPY of thousands of rows.
        cur.execute("SET LOCAL statement_timeout = 0")
        cur.execute("SELECT COUNT(*) FROM jobs")
        if cur.fetchone()[0] and not replace:
            raise SystemExit("Supabase already has jobs; rerun with --replace to overwrite them.")
        if replace:
            cur.execute("TRUNCATE " + ", ".join(TABLES) + " RESTART IDENTITY CASCADE")
        for t in TABLES:
            cols = [r[1] for r in lite.execute(f"PRAGMA table_info({t})")]
            cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = %s", (t,))
            pg_cols = {r[0] for r in cur.fetchall()}
            missing = [c for c in cols if c not in pg_cols]
            if missing:
                raise SystemExit(f"{t}: Supabase table lacks columns {missing}")
            with cur.copy(f"COPY {t} ({', '.join(cols)}) FROM STDIN") as cp:
                for row in lite.execute(f"SELECT {', '.join(cols)} FROM {t}"):
                    cp.write_row(tuple(row))
            if "id" in cols:  # next generated id continues after the copied ones
                cur.execute(f"SELECT setval(pg_get_serial_sequence('{t}', 'id'), "
                            f"COALESCE(MAX(id), 1), MAX(id) IS NOT NULL) FROM {t}")
            print(f"copied {t}", flush=True)
    pg_raw.commit()


def main(argv=None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sqlite", default=str(ROOT / "data" / "jobs.db"))
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if not os.environ.get("SUPABASE_DB_URL", "").strip():
        print("SUPABASE_DB_URL is not set in .env", file=sys.stderr)
        return 1
    lite = sqlite3.connect(args.sqlite)
    pg = db.connect_pg()
    try:
        db.init_schema(pg)
        if not args.check:
            copy_all(pg._raw, lite, args.replace)
        bad = 0
        for t, n_lite, n_pg in _counts(pg, lite):
            flag = "" if n_lite == n_pg or args.check else "  <-- MISMATCH"
            bad += bool(flag)
            print(f"{t}: sqlite {n_lite} -> supabase {n_pg}{flag}")
        return 1 if bad else 0
    finally:
        pg.close()
        lite.close()


if __name__ == "__main__":
    sys.exit(main())
