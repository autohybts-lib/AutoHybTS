"""Execute the interactive Python listings of Section 5 in document order."""
import os, sys, re, tempfile, contextlib
from pathlib import Path
from code import InteractiveInterpreter
root=Path(__file__).resolve().parent
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
os.environ['AUTOHYBTS_RDATASETS_DIR']=str(root)
source=(root/'examples.tex').read_text(encoding='utf-8')
blocks=re.findall(r'\\begin{CodeInput}\n(.*?)\\end{CodeInput}',source,re.S)
with tempfile.TemporaryDirectory() as td, contextlib.chdir(td):
    os.environ['AUTOHYBTS_DATA_DIR']=td+'/cache'
    interp=InteractiveInterpreter()
    for i,block in enumerate(blocks, start=1):
        if block.startswith('$'):continue
        print('BLOCK',i,flush=True)
        for statement in re.split(r'^>>> ',block,flags=re.M):
            if statement.strip():
                stmt=re.sub(r'^\.\.\. ?','',statement,flags=re.M)
                exec(compile(stmt,'listing','single'),interp.locals)
