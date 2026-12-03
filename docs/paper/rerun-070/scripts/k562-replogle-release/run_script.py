"""Run an existing analysis script unchanged under python -I -B: put its own folder first on sys.path
(which -I removes) and execute it as __main__ with the remaining arguments."""
import runpy, sys
sys.dont_write_bytecode = True
from pathlib import Path
script = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(script.parent))
sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name='__main__')
