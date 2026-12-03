"""Why nine memory-monitoring logs did not match their recorded hashes (28 November 2026, post hoc).
For each failing log, finds the prefix of whole lines whose SHA-256 equals the recorded hash.

usage: python3 -I memory_log_hashes.py <returned archive root> <AUDIT.json> > memory_log_hashes.out
"""
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
fails = json.load(open(sys.argv[2]))['integrity']['arm_output_hash_failures']
for rel in fails:
    p = root / rel
    want = json.load(open(p.parent / 'SUMMARY.json'))['outputs']['memory.csv']
    data = p.read_bytes()
    lines = data.splitlines(keepends=True)
    hit = None
    for k in range(len(lines) + 1):
        if hashlib.sha256(b''.join(lines[:k])).hexdigest() == want:
            hit = k; break
    # also try byte prefixes ending at any position (in case of partial line)
    byte_hit = None
    if hit is None:
        for n in range(len(data) + 1):
            if hashlib.sha256(data[:n]).hexdigest() == want:
                byte_hit = n; break
    mon = json.load(open(p.parent / 'monitor.json'))
    print(f'{rel}: lines={len(lines)} prefix_match_lines={hit} byte_prefix={byte_hit} header={lines[0].strip()[:80]!r} last={lines[-1].strip()[:80]!r} monitor_keys={list(mon)[:8]}')
