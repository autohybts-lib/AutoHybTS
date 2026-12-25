"""Run the JSS numerical examples in a new, independent output directory."""
import os
import shutil
import subprocess
import sys
import tempfile
from difflib import unified_diff
from pathlib import Path

import autohybts

if autohybts.__version__ != "1.0.0rc7":
    raise RuntimeError("Install the rc7 wheel or source archive first.")
source = Path(__file__).resolve().parent
root = Path(tempfile.mkdtemp(prefix="autohybts-jss-"))
print("Results:", root, flush=True)
for file in source.iterdir():
    if file.is_file() and file.suffix in {".py", ".tex", ".csv", ".txt"} and "_output." not in file.name:
        shutil.copyfile(file, root / file.name)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["AUTOHYBTS_RDATASETS_DIR"] = str(root)
os.environ["AUTOHYBTS_DATA_DIR"] = str(root / "cache")
os.environ["PYTHONUNBUFFERED"] = "1"
subprocess.run([sys.executable, "prepare_annual.py"], cwd=root, check=True)
failed = False
for script, reference in [("run", "reference_05"), ("exemplo02", "referencia_02"),
                          ("exemplo23", "referencia_23")]:
    output = root / (script + "_output.txt")
    print("Running", script, flush=True)
    with output.open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, script + ".py"], stdout=stream, cwd=root, check=True)
    original = (root / (reference + ".txt")).read_text(encoding="utf-8").splitlines()
    new = output.read_text(encoding="utf-8").splitlines()
    if original != new:
        failed = True
        print("\n".join(list(unified_diff(original, new))[:40]))
    else:
        print("Reference matched", reference, flush=True)
subprocess.run([sys.executable, "check_tables.py"], cwd=root, check=True)
sys.exit(int(failed))
