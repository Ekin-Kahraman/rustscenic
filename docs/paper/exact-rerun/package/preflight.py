"""Load test on the login node before anything is submitted: both tools and the budget worker on 300 cells, two threads."""
import json
import subprocess
import sys
from pathlib import Path

work, inputs = Path(sys.argv[1]), Path(sys.argv[2])
state = json.loads((work / 'submission.json').read_text())
db, out = state['database']['path'], work / 'preflight'
annotations = str(inputs / 'motifs/mouse-gene-annotations.tbl')
commands = {
    f'{tool}-{panel}': [sys.executable, str(work / 'stage/samenode/worker.py'), '--tool', tool, '--inputs', str(inputs / panel),
                        '--cells', '300', '--seed', '777', '--db', db, '--annotations', annotations, '--threads', '2',
                        '--out', str(out / f'{tool}-{panel}')]
    for tool, panel in (('rustscenic', 'atlas'), ('pyscenic', 'atlas'), ('rustscenic', 'fullpanel'))}
commands['budget-trees25'] = [sys.executable, str(work / 'stage/budget/sweep.py'), '--inputs', str(inputs / 'atlas'),
                              '--motifs', str(inputs / 'motifs'), '--cells', '300', '--seed', '777', '--setting', 'trees25',
                              '--out', str(out / 'budget-trees25')]
checks = {}
for name, command in commands.items():
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=1500)
        checks[name] = {'exit_code': done.returncode, 'tail': (done.stdout + done.stderr)[-1500:]}
    except subprocess.TimeoutExpired:
        checks[name] = {'exit_code': None, 'tail': 'timed out after 25 minutes'}
print(json.dumps({'ok': all(c['exit_code'] == 0 for c in checks.values()), 'checks': checks}))
