"""Check Tables 4 and 5 and the Section 5 outputs against the manuscript."""
import csv
from pathlib import Path
import re
from statistics import mean, median

base = Path(__file__).resolve().parent
source = (base / "examples.tex").read_text(encoding="utf-8")

def check(condition, description):
    if not condition:
        raise ValueError(description)

def table(label):
    return source.split(r"\label{tab:" + label + "}")[0].rsplit(r"\begin{tabular}", 1)[1]

def lines(block):
    return [line.rstrip() for line in block.strip("\n").splitlines()]

# Interactive blocks with no displayed result have no CodeOutput.
blocks = re.split(r"^BLOCK [0-9]+\n", (base/"run_output.txt").read_text(), flags=re.M)
actual = [lines(block) for block in blocks if block.strip()]
printed = re.findall(r"\\begin{CodeOutput}\n(.*?)\\end{CodeOutput}", source, re.S)
check(actual == [lines(block) for block in printed], "Section 5 output differs")
print("Section 5:", len(actual), "displayed outputs matched")

# Read paired losses and recorded gains rather than dividing rounded entries.
log = (base/"exemplo02_output.txt").read_text().splitlines()
origins = {line.split()[0]:line.split()[3] for line in log if line.startswith("select-")}
pairs = [line.split() for line in log if re.match(r"^\s*\d+\s+residual\s+\w+\s+True\s+select-",line)]
check(len(pairs) == 3, "Expected three selection origins")
base_errors, corrected, gains = [], [], []
for pair in pairs:
    left, right, gain = map(float, pair[-4:-1])
    base_errors.append(left)
    corrected.append(right)
    gains.append(gain)
    percent = f"{100*gain:.2f}"
    if gain < 0:
        percent = "$" + percent + "$"
    row = f"{origins[pair[4]]} & {left:.4f} & {right:.4f} & {percent}"
    check(row in table("origens"), row)
print("Table 4 matched. Mean MASEs %.4f, %.4f. Relative change %.1f%%. Median gain %.2f%%." %
      (mean(base_errors), mean(corrected), 100*(1-mean(corrected)/mean(base_errors)), 100*median(gains)))

# Table 5 uses full precision before multiplying exchange errors by 100000.
with (base/"table5_output.csv").open() as stream:
    values = {r[0]:list(map(float,r[1:])) for r in list(csv.reader(stream))[1:]}
for key, n, scale, decimals in [("sunspot",67,1,4),("lynx",14,1,4),("exchange",52,1e5,1)]:
    cells = [str(n)] + [f"{x*scale:.{decimals}f}" for x in values[key]]
    row = " & ".join(cells)
    check(row in table("casos"), row)
    print("Table 5", key, row)
print("Lynx MSE reduction %.1f%%" % (100*(1-values["lynx"][1]/values["lynx"][0])))

# Lock all nine displayed and unscaled test results to the rc6 reference.
check((base/"table5_output.csv").read_text() == (base/"table5_reference.csv").read_text(),
      "Unscaled Table 5 MSE values differ from the rc6 reference at 15 significant digits")
