"""Baixa a base AI4I 2020 do repositório da UCI para data/raw/ai4i2020.csv.

Fonte: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
Licença: CC BY 4.0. Autor: Stephan Matzka.

Uso: python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai4i2020.csv"
EXPECTED_ROWS = 10_000


def main() -> None:
    if TARGET.exists():
        print(f"Já existe: {TARGET}")
        return
    print(f"Baixando {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        content = archive.read("ai4i2020.csv")
    rows = content.decode("utf-8-sig").strip().count("\n")
    if rows != EXPECTED_ROWS:
        raise SystemExit(f"Arquivo inesperado: {rows} linhas, esperado {EXPECTED_ROWS}")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(content)
    print(f"Salvo em {TARGET} (sha256 {hashlib.sha256(content).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
