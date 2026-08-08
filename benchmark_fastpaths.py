from __future__ import annotations

import os
import statistics
import tempfile
import time
from pathlib import Path

root = Path(tempfile.mkdtemp(prefix="barsan-benchmark-"))
os.environ.update(
    {
        "ENVIRONMENT": "test",
        "DATABASE_URL": f"sqlite:///{root / 'bench.db'}",
        "UPLOAD_DIR": str(root / "uploads"),
        "UPLOAD_SESSION_DIR": str(root / "upload-sessions"),
        "BACKUP_DIR": str(root / "backups"),
        "AI_PROVIDER": "local",
        "HEALTH_MONITOR_ENABLED": "false",
        "AUTO_BACKUP_ENABLED": "false",
    }
)

import main  # noqa: E402


def measure(callable_, count: int = 500) -> dict[str, float]:
    samples=[]
    for _ in range(count):
        started=time.perf_counter_ns();callable_();samples.append((time.perf_counter_ns()-started)/1_000_000)
    ordered=sorted(samples)
    return {
        "median_ms":round(statistics.median(samples),4),
        "p95_ms":round(ordered[int(len(ordered)*0.95)-1],4),
        "max_ms":round(max(samples),4),
    }


def main_benchmark() -> None:
    main.init_storage();main.ensure_schema();main.seed_admin()
    with main.get_db() as db:
        owner=int(db.execute("SELECT id FROM users WHERE is_owner=1 LIMIT 1").fetchone()["id"])
    main.upsert_faq_rows(
        [{"question":"ساعت پاسخ‌گویی چیست؟","answer":"از ۹ تا ۱۷.","aliases":["ساعت کاری"],"is_active":True}],
        owner,
    )
    main.find_faq_answer("ساعت کاری چطور است؟",None,True)
    main.store_cached_answer("نمونه کش سریع",False,None,True,"پاسخ آماده",[],"benchmark")
    print("faq_l1",measure(lambda:main.find_faq_answer("ساعت کاری چطور است؟",None,True)))
    print("answer_l1",measure(lambda:main.find_cached_answer("نمونه کش سریع",False,None,True)))
    print("math",measure(lambda:main.direct_math_answer("۲۰۰۰ - ۳۰۰ چقدر می‌شود؟")))


if __name__ == "__main__":
    main_benchmark()
