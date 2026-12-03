"""Human review of the outbox: list what is waiting, show a draft, approve it or reject it.

Usage:  python tools/review.py [--client NAME] [--db PATH]     list queued/approved/held items
        python tools/review.py --show ID                        print one email in full
        python tools/review.py --approve ID                     release it now, without waiting out the window
        python tools/review.py --reject ID                      it will never be sent

.env variables: none.
Files:  data/jobs.db (reads and writes outbox.status only).
State:  approve moves queued/held -> approved; reject moves queued/approved/held/send_failed -> rejected.
        A row that is sent or being sent is never touched. Approving does not skip the sender's
        final re-check of the draft.
Output: a table on stdout; exit 0 on success, 1 when the id is unknown or its status does not allow
        the action.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/review.py`
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from tools import db  # noqa: E402

APPROVABLE = ("queued", "held")
REJECTABLE = ("queued", "approved", "held", "send_failed")


def _transition(conn, outbox_id: int, allowed: tuple, new: str) -> bool:
    cur = conn.execute(
        f"UPDATE outbox SET status = ? WHERE id = ? AND status IN ({','.join('?' * len(allowed))})",
        (new, outbox_id, *allowed))
    conn.commit()
    return cur.rowcount == 1


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")  # same database as the pipeline (Supabase when configured)
    ap = argparse.ArgumentParser(description="Review the outbox.")
    ap.add_argument("--db", default=str(ROOT / "data" / "jobs.db"))
    ap.add_argument("--client", help="only this client's items")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--approve", type=int, metavar="ID")
    group.add_argument("--reject", type=int, metavar="ID")
    group.add_argument("--show", type=int, metavar="ID")
    args = ap.parse_args(argv)
    conn = db.connect(Path(args.db))
    try:
        db.init_schema(conn)
        if args.show is not None:
            row = conn.execute("SELECT * FROM outbox WHERE id = ?", (args.show,)).fetchone()
            if row is None:
                print(f"no outbox item {args.show}", file=sys.stderr)
                return 1
            print(f"id {row['id']}  status {row['status']}  client {row['client']}  job {row['job_id']}")
            print(f"to: {row['to_email']}\nsubject: {row['subject']}\ncv: {row['cv_path']}")
            if row["error"]:
                print(f"note: {row['error']}")
            print(f"\n{row['body']}")
            return 0
        for flag, allowed, new in ((args.approve, APPROVABLE, "approved"),
                                   (args.reject, REJECTABLE, "rejected")):
            if flag is not None:
                if _transition(conn, flag, allowed, new):
                    print(f"item {flag} {new}")
                    return 0
                print(f"item {flag} not found or its status does not allow it ({new})", file=sys.stderr)
                return 1
        sql = ("SELECT id, client, status, to_email, subject, created_at FROM outbox "
               "WHERE status IN ('queued', 'approved', 'held', 'send_failed')")
        params: tuple = ()
        if args.client:
            sql, params = sql + " AND client = ?", (args.client,)
        rows = conn.execute(sql + " ORDER BY created_at, id", params).fetchall()
        if not rows:
            print("nothing waiting")
        for r in rows:
            print(f"{r['id']:>5}  {r['status']:<11} {r['client']:<10} {r['to_email']:<32} "
                  f"{r['created_at']}  {r['subject']}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
