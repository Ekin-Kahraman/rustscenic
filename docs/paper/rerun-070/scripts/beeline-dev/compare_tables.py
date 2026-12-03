"""Compare two result folders file by file (numeric max abs difference)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
skip = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else set()
for f in sorted(b_dir.glob('*.csv')):
    if f.name in skip:
        continue
    a_path = a_dir / f.name
    if not a_path.exists():
        print(f.name, 'MISSING in', a_dir); continue
    if f.stat().st_size < 3:
        print(f.name, "empty in both" if a_path.stat().st_size < 3 else "empty published only"); continue
    a, b = pd.read_csv(a_path), pd.read_csv(f)
    if a.shape != b.shape:
        print(f.name, 'shape', a.shape, b.shape); continue
    num = b.select_dtypes('number').columns
    text_same = (a.drop(columns=num).astype(str).values == b.drop(columns=num).astype(str).values).all()
    diff = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
    print(f'{f.name}: text identical={text_same}, max numeric abs diff={diff:.3g}')
