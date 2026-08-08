from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import main


def validate(name: str, html: str) -> int:
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.I | re.S)
    if not scripts:
        raise SystemExit(f"{name}: no inline JavaScript found")
    checked = 0
    for index, script in enumerate(scripts, 1):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as handle:
            handle.write(script)
            path = Path(handle.name)
        try:
            subprocess.run(["node", "--check", str(path)], check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise SystemExit("Node.js is required for frontend validation") from exc
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"{name} script {index} failed JavaScript syntax validation:\n{exc.stderr}") from exc
        finally:
            path.unlink(missing_ok=True)
        checked += 1
    return checked


if __name__ == "__main__":
    total = validate("MAIN_HTML", main.MAIN_HTML) + validate("WIDGET_HTML", main.WIDGET_HTML)
    print(f"BARSAN_FRONTEND_VALIDATION_OK scripts={total}")
