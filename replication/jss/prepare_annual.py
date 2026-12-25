"""Recover the exact two annual CSVs when they are omitted from an archive."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

base = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/"
files = {
    "lynx.csv": "0766d4043eb8a20ac83afefff1c78063beff3891571c59e8e38d72503ca86cf1",
    "sunspot.year.csv": "f6d6b62da79feac7408cd876efff2bf9c9853fd6b76b59ed3717a51d997764f9",
}
for name, expected in files.items():
    path = Path(__file__).resolve().with_name(name)
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(base + name, timeout=45) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Check source and LF line endings for " + name)
    if not path.exists():
        path.write_bytes(raw)
    print(name, "verified")
