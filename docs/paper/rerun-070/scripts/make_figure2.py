"""Main-text Figure 2 from the RustScenic 0.7.0 stopping-rule tables (1 December 2026).

python3 -I make_figure2.py

Stages the unchanged stopping-rule figure script (beeline-dev/make_figure.py, byte-identical to
docs/paper/stopping-rule/make_figure.py) in a temporary folder with the 0.7.0 tables from
data/stopping-rule (RustScenic refitted with 0.7.0; arboreto networks unchanged), runs it, and
copies stopping-rule.{pdf,png,svg} to rerun-070/figures.
"""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RERUN = HERE.parent
SCRIPT = HERE / 'beeline-dev/make_figure.py'
ORIGINAL = RERUN.parent / 'stopping-rule/make_figure.py'
assert hashlib.sha256(SCRIPT.read_bytes()).digest() == hashlib.sha256(ORIGINAL.read_bytes()).digest()

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    shutil.copyfile(SCRIPT, work / 'make_figure.py')
    for folder in ('beeline-dev', 'beeline-confirmation'):
        shutil.copytree(RERUN / 'data/stopping-rule' / folder, work / 'results' / folder)
    subprocess.run([sys.executable, '-I', str(work / 'make_figure.py')], check=True, cwd=work)
    (RERUN / 'figures').mkdir(exist_ok=True)
    for ext in ('pdf', 'png', 'svg'):
        shutil.copyfile(work / 'results/figures' / f'stopping-rule.{ext}', RERUN / 'figures' / f'stopping-rule.{ext}')
print('written stopping-rule.{pdf,png,svg} in', RERUN / 'figures')
