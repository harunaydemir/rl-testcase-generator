"""TestGenEvalLite ve TestGenEval'den data/*.jsonl alt kümesi hazırlar.

Proje kök klasöründe çalıştırılır:  python veri_hazirla.py
Yalnızca tek başına çalışabilen ve modül düzeyinde fonksiyonu olan dosyalar alınır.
"""
import ast
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LIMIT = 30
MAX_PAGES = 100  # indirilen içerik ne derse desin döngü en fazla bu kadar sayfa döner
URL = ("https://datasets-server.huggingface.co/rows?dataset=kjain14%2F{}"
       "&config=default&split=test&offset={}&length=20")


def fetch(name, offset):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(name, offset), timeout=60) as resp:
                return json.load(resp)
        except OSError as exc:
            print("  indirme hatasi, tekrar deneniyor:", exc)
            time.sleep(5 * (attempt + 1))
    return None


def entry_point(code):
    """Kod tek başına çalışıyorsa ilk modül düzeyi fonksiyonun adı, yoksa None."""
    try:
        names = [n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
        if not names:
            return None
        subprocess.run([sys.executable, "-c", "import sys; exec(sys.stdin.read(), {'__name__': 'solution'})"],
                       input=code.encode("utf-8"), env=None, timeout=5, check=True, capture_output=True)
    except (SyntaxError, ValueError, subprocess.SubprocessError):
        return None
    return names[0]


def build(dataset, out_name, used):
    rows, offset, total = [], 0, 1
    for _ in range(MAX_PAGES):
        if len(rows) >= LIMIT or offset >= total:
            break
        page = fetch(dataset, offset)
        if page is None:
            break
        total = int(page["num_rows_total"])
        for item in page["rows"]:
            row = item["row"]
            code, task_id = row.get("code_src"), str(row.get("id"))
            if not code or task_id in used or "code_src" in item.get("truncated_cells", []):
                continue
            name = entry_point(code)
            if name and len(rows) < LIMIT:
                rows.append({"task_id": task_id, "entry_point": name, "code": code})
                used.add(task_id)
        offset += 20
        print(f"  {out_name}: {min(offset, total)}/{total} tarandi, {len(rows)} uygun")
    if rows:
        Path("data").mkdir(exist_ok=True)
        text = "".join(json.dumps(r) + "\n" for r in rows)
        Path("data", out_name + ".jsonl").write_text(text, encoding="utf-8")
    print(f"{out_name}: {len(rows)} ornek kaydedildi")


if __name__ == "__main__":
    seen = set()
    build("testgenevallite", "TestGenEvalLite", seen)
    build("testgeneval", "TestGenEval", seen)
