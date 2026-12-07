"""RustScenic exact-binning reruns on Minerva (December 2026): one command submits everything; the collector returns what exists.

submit   package checksums; inputs (two bundled ZIPs, every file SHA-256 checked, including the public mouse cisTarget
         database); a fresh environment under work/env (standalone CPython 3.11.8, hash-pinned PyPI packages, rustscenic 0.7.0 wheel);
         load test; jobs; collector
retry    after every job has ended: resubmits only jobs with an unfinished arm, keeping finished arms
worker   one LSF job: its arms in order, each a monitored subprocess with its own time and memory limit
collect  RUN-STATUS.json, inventory and work/SEND_BACK.tar.gz (split above 850 MB)

Families
  samenode  RustScenic 0.7.0 (public pipeline.run, defaults) and pySCENIC 0.12.1 in the same LSF job on the same node,
            3,000-gene atlas panel, 20,000 / 100,000 / 500,000 / 1,306,127 cells, seeds 777-779
  fullpanel the same two tools on a full panel: 100,000 atlas cells, every gene passing the SCENIC protocol filter and
            every TF of the SCENIC mouse list among them, seeds 777 and 778
  budget    RustScenic 0.7.0 tree budgets (25 to 1,000 trees, no early stopping) against the current and original
            stopping rules, 20,000 and 100,000 atlas cells, seeds 777-779, each followed by regulon construction
"""
import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT, digest, read_json, write_json, verify_package

THREADS = 16
HOUR = 3600
PREFIX = 'rs-exact-'
SMOKE = os.environ.get('RERUN_SMOKE') == '1'
EXPECTED = read_json(ROOT / 'expected-inputs.json')
INPUTS_FOLDER = 'rustscenic-rerun-exact-inputs'
DB = EXPECTED['database']
FAMILIES = ('samenode', 'fullpanel', 'budget')
BUDGETS = ('current', 'original', 'trees25', 'trees50', 'trees100', 'trees250', 'trees500', 'trees1000')


def arm(name, family, args, out, timeout_h, interval=1.0):
    return dict(name=name, family=family, args=[str(a) for a in args], out=out, timeout_s=int(timeout_h * HOUR),
                interval=interval)


def job(family, memory, wall, arms):
    return dict(family=family, memory=memory, wall=wall, arms=arms)


def tool_arm(tool, family, inputs, cells, seed, out, hours):
    return arm(tool, family, ['{STAGE}/samenode/worker.py', '--tool', tool, '--inputs', inputs, '--cells', cells,
                              '--seed', seed, '--db', '{DB}', '--annotations', '{INPUTS}/motifs/mouse-gene-annotations.tbl',
                              '--threads', THREADS, '--out', f'{{WORK}}/{out}/{tool}'], f'{out}/{tool}', hours)


def build_plan():
    """Every job: LSF memory per slot (MB), wall time, ordered arms. Paths use {WORK}, {STAGE}, {INPUTS}, {DB}."""
    plan = {}
    # samenode: per size, memory per slot (MB), LSF wall, RustScenic and pySCENIC arm time limits (hours)
    sizes = {20000: (4000, '03:00', 1, 2), 100000: (4000, '04:00', 1, 3),
             500000: (8000, '08:00', 2, 6), 1306127: (11000, '12:00', 3, 9)}
    for cells, (memory, wall, rust_h, py_h) in sizes.items():
        for seed in (777, 778, 779):
            case = f'samenode/n{cells}-seed{seed}'
            arms = [tool_arm('rustscenic', 'samenode', '{INPUTS}/atlas', cells, seed, case, rust_h),
                    tool_arm('pyscenic', 'samenode', '{INPUTS}/atlas', cells, seed, case, py_h)]
            plan[f's-n{cells}-s{seed}'] = job('samenode', memory, wall, arms if seed % 2 else arms[::-1])
    for seed in (777, 778):
        case = f'fullpanel/n100000-seed{seed}'
        arms = [tool_arm('rustscenic', 'fullpanel', '{INPUTS}/fullpanel', 100000, seed, case, 8),
                tool_arm('pyscenic', 'fullpanel', '{INPUTS}/fullpanel', 100000, seed, case, 20)]
        plan[f'f-n100000-s{seed}'] = job('fullpanel', 8000, '30:00', arms if seed % 2 else arms[::-1])
    for cells, (wall, hours) in {20000: ('08:00', 2), 100000: ('20:00', 5)}.items():
        for seed in (777, 778, 779):
            arms = [arm(setting, 'budget', ['{STAGE}/budget/sweep.py', '--inputs', '{INPUTS}/atlas',
                                            '--motifs', '{INPUTS}/motifs', '--cells', cells, '--seed', seed,
                                            '--setting', setting, '--out', f'{{WORK}}/budget/n{cells}-seed{seed}/{setting}'],
                        f'budget/n{cells}-seed{seed}/{setting}', hours)
                    for setting in BUDGETS]
            plan[f'b-n{cells}-s{seed}'] = job('budget', 4000, wall, arms)
    return plan


PLAN = build_plan()
if SMOKE:
    sys.path.insert(0, os.environ['RERUN_SMOKE_DIR'])
    from smoke_overrides import apply as _smoke_apply  # only in the local smoke-test folder, never in the ZIP
    PLAN = _smoke_apply(PLAN)
JOBS = list(PLAN)
TIMING_FAMILIES = ('samenode', 'fullpanel')
TIMING_PARALLEL = 4  # at most four timing jobs at once, so they do not all compete for scratch I/O


def inputs_root(base):
    return Path(os.environ.get('RERUN_INPUTS', base / INPUTS_FOLDER))


def db_path(base):
    return inputs_root(base) / DB['path']


def check_inputs(base):
    """Every bundled input against its recorded SHA-256. Returns the list of problems (empty if all are present)."""
    root, problems = inputs_root(base), []
    for relative, sha in EXPECTED['files'].items():
        path = root / relative
        if not path.is_file():
            problems.append(f'missing: {path}')
        elif digest(path) != sha:
            problems.append(f'SHA-256 mismatch: {path}')
    return problems


ENV_DIR = ROOT / 'resources/env'


def unpack_pinned(tarball, sha256, target):
    if digest(tarball) != sha256:
        raise RuntimeError(f'{tarball.name} does not match its recorded SHA-256')
    if not target.exists():
        temporary = target.with_name(target.name + '.partial')
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        with tarfile.open(tarball) as archive:
            for member in archive.getmembers():
                if Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                    raise ValueError(f'Unsafe path in {tarball.name}')
            archive.extractall(temporary)
        temporary.replace(target)
    return target


def build_environment(work):
    """work/env: bundled standalone CPython 3.11.8 and uv (SHA-256 pinned), every package from PyPI pinned by hash at the
    versions of the earlier runs (resources/env/requirements-env.txt: pySCENIC 0.12.1, arboreto 0.1.6, scikit-learn 1.3.2,
    dask 2023.4.1 and the rest), and the rustscenic 0.7.0 PyPI wheel (bundled). Needs internet on the login node."""
    builds = read_json(ENV_DIR / 'BUILDS.json')
    key = os.environ.get('RERUN_ENV_PLATFORM', 'linux-x86_64')
    python_build, uv_build = builds['python'][key], builds['uv'][key]
    python_tar = Path(os.environ.get('RERUN_PYTHON_TARBALL', ENV_DIR / python_build['file']))
    uv_tar = Path(os.environ.get('RERUN_UV_TARBALL', ENV_DIR / uv_build['file']))
    python = unpack_pinned(python_tar, python_build['sha256'], work / 'env-python') / 'python/bin/python3.11'
    uv = unpack_pinned(uv_tar, uv_build['sha256'], work / 'env-uv') / uv_build['binary']
    env = {**os.environ, 'UV_CACHE_DIR': os.environ.get('RERUN_UV_CACHE', str(work / 'uv-cache')), 'UV_NO_CONFIG': '1',
           'UV_PYTHON_DOWNLOADS': 'never', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}
    wheels = Path(os.environ.get('RERUN_WHEELS', ROOT / 'resources/wheels'))
    requirement = Path(os.environ.get('RERUN_REQUIREMENTS', ROOT / 'requirements-070.txt'))
    venv = work / 'env'
    with (work / 'environment-build.log').open('a') as stream:
        if not (venv / 'bin/python').exists():
            subprocess.run([str(uv), 'venv', '--python', str(python), str(venv)], check=True, stdout=stream,
                           stderr=subprocess.STDOUT, env=env)
        subprocess.run([str(uv), 'pip', 'install', '--python', str(venv / 'bin/python'), '--require-hashes', '--no-deps',
                        '--no-build', '--find-links', str(ENV_DIR / 'wheels'), '-r', str(ENV_DIR / 'requirements-env.txt')],
                       check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
        subprocess.run([str(uv), 'pip', 'install', '--python', str(venv / 'bin/python'), '--require-hashes', '--no-deps',
                        '--no-index', '--find-links', str(wheels), '-r', str(requirement)],
                       check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
    return venv / 'bin/python'


def stage(work):
    """work/stage: copies of the packaged scripts; the jobs run only these copies."""
    target = work / 'stage'
    if target.exists():
        shutil.rmtree(target)
    (target / 'lib').mkdir(parents=True)
    for name in ('common.py', 'monitoring.py'):
        shutil.copy2(ROOT / name, target / 'lib' / name)
    for family in ('samenode', 'budget'):
        shutil.copytree(ROOT / 'families' / family, target / family)
    write_json(work / 'stage.json', {'scripts': {str(p.relative_to(target)): digest(p) for p in sorted(target.rglob('*.py'))}})


def preflight(work, python):
    env = {**os.environ, 'PYTHONPATH': str(work / 'stage/lib'), 'RAYON_NUM_THREADS': '2', 'PYTHONNOUSERSITE': '1'}
    done = subprocess.run([str(python), str(ROOT / 'preflight.py'), str(work), str(inputs_root_from_state(work))],
                          capture_output=True, text=True, env=env, timeout=1800)
    try:
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        result = {'ok': False, 'exit_code': done.returncode, 'error': (done.stdout + done.stderr)[-4000:]}
    write_json(work / 'preflight.json', result)
    return result


def inputs_root_from_state(work):
    return Path(read_json(work / 'submission.json')['inputs']) if (work / 'submission.json').exists() else Path(os.environ['RERUN_INPUTS_ROOT'])


def submit_one(account, name, work, python, deps=(), resume=False):
    collector = name == 'collect'
    spec = dict(memory=8000, wall='04:00') if collector else PLAN[name]
    threads = 1 if collector else THREADS
    command = shlex.join(['bash', str(ROOT / 'job.sh'), name, str(work), str(python)] + (['resume'] if resume else []))
    request = ['bsub', '-P', account, '-q', 'premium', '-n', str(threads), '-W', spec['wall'],
               '-R', f"span[hosts=1] rusage[mem={spec['memory']}]", '-J', PREFIX + name,
               '-o', str(work / f'lsf/{name}-%J.out'), '-e', str(work / f'lsf/{name}-%J.err')]
    if deps:
        request += ['-w', ' && '.join(deps)]
    try:
        run = subprocess.run(request + [command], capture_output=True, text=True)
    except OSError as exc:
        return {'status': 'submission_failed', 'message': str(exc)}
    message = (run.stdout + run.stderr).strip()
    match = re.search(r'Job <([0-9]+)>', message)
    print(name + ': ' + (message.splitlines()[-1] if message else ''), flush=True)
    if run.returncode == 0 and match:
        return {'status': 'submitted', 'id': int(match[1]), 'threads': threads, 'memory_per_slot_mb': spec['memory'],
                'walltime': spec['wall'], 'message': message}
    return {'status': 'submission_failed', 'exit_code': run.returncode, 'message': message}


def submit_all(account, work, python, names, state, resume=False):
    timing = []
    for name in names:
        deps = []
        if PLAN[name]['family'] in TIMING_FAMILIES:
            if len(timing) >= TIMING_PARALLEL and 'id' in state['jobs'].get(timing[-TIMING_PARALLEL], {}):
                deps.append(f"ended({state['jobs'][timing[-TIMING_PARALLEL]]['id']})")
            timing.append(name)
        state['jobs'][name] = submit_one(account, name, work, python, deps=deps, resume=resume)
        write_json(work / 'submission.json', state)
    ids = [state['jobs'][n]['id'] for n in names if 'id' in state['jobs'][n]]
    if not ids:
        collect(work)
        raise RuntimeError('No jobs accepted; return work/SEND_BACK files.')
    state['collector'] = submit_one(account, 'collect', work, python, [f'ended({x})' for x in ids])
    write_json(work / 'submission.json', state)
    if state['collector']['status'] != 'submitted':
        print('After the jobs finish, run bash collect.sh', flush=True)
    print(f'Return {work}/SEND_BACK.tar.gz and {work}/SEND_BACK.sha256', flush=True)


def submit(account, base, work):
    if not re.fullmatch(r'acc_[A-Za-z0-9_-]+', account):
        raise ValueError('Expected a Minerva allocation beginning acc_')
    signature = verify_package()
    (work / 'lsf').mkdir(parents=True, exist_ok=True)
    with (work / '.submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (work / 'submission.json').exists():
            raise RuntimeError('Existing submission. Use bash retry.sh for unfinished jobs, or a fresh RUSTSCENIC_WORK folder.')
        skip = sorted(filter(None, os.environ.get('RERUN_SKIP_FAMILIES', '').split(',')))
        if set(skip) - set(FAMILIES):
            raise ValueError(f'RERUN_SKIP_FAMILIES may only name {", ".join(FAMILIES)}')
        names = [n for n in JOBS if PLAN[n]['family'] not in skip]
        print('Checking the bundled inputs (a few minutes for the large files)...', flush=True)
        problems = check_inputs(base)
        if problems:
            write_json(work / 'INPUT-CHECK.json', {'problems': problems, 'inputs_root': str(inputs_root(base))})
            for line in problems:
                print('  ' + line, flush=True)
            raise SystemExit(f'Inputs incomplete: unzip the inputs ZIP beside this folder (it creates {INPUTS_FOLDER}/). '
                             'Nothing was submitted.')
        free = shutil.disk_usage(work).free / 1024 ** 3
        need = 60 + 4
        print(f'Scratch: about {need} GiB needed in work/; {free:.0f} GiB are free.', flush=True)
        if not SMOKE and free < need:
            raise SystemExit(f'Only {free:.0f} GiB free in {work}; {need} GiB are needed. Nothing was submitted.')
        print('Building the Python environment under work/env (a few minutes; needs internet for PyPI)...', flush=True)
        try:
            python = Path(os.environ['RERUN_SMOKE_PYTHON']) if SMOKE else build_environment(work)
        except Exception:
            (work / 'environment-build-error.txt').write_text(traceback.format_exc())
            raise SystemExit('The environment build failed; nothing was submitted. Please send back '
                             'work/environment-build.log and work/environment-build-error.txt.')
        stage(work)
        state = {'account': account, 'package_signature': signature, 'base': str(base), 'inputs': str(inputs_root(base)),
                 'python': str(python), 'jobs': {}, 'retries': [], 'skipped_families_by_request': skip,
                 'not_submitted': {n: {'reason': 'skipped by request (RERUN_SKIP_FAMILIES)'} for n in JOBS if n not in names},
                 'database': {**DB, 'path': str(db_path(base))}}
        write_json(work / 'submission.json', state)
        check = preflight(work, python)
        print('Load test: ' + ('passed' if check.get('ok') else 'FAILED'), flush=True)
        if not check.get('ok'):
            (work / 'submission.json').rename(work / 'submission-not-made.json')
            raise SystemExit(f'Load test failed; nothing was submitted. Please send back {work}/preflight.json.')
        print(f'Submitting {len(names)} jobs.', flush=True)
        submit_all(account, work, python, names, state)


def arm_done(work, job_name, spec):
    path = work / 'state' / job_name / f"{spec['name']}.json"
    return path.exists() and read_json(path).get('status') == 'complete'


def unfinished(work):
    return [n for n in JOBS if not all(arm_done(work, n, s) for s in PLAN[n]['arms'])]


def retry(account, base, work):
    verify_package()
    with (work / '.submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (work / 'submission.json').exists():
            raise RuntimeError('Nothing to retry: no earlier submission in this work folder. Use bash start.sh.')
        state = read_json(work / 'submission.json')
        try:
            running = subprocess.run(['bjobs', '-noheader', '-J', PREFIX + '*'], capture_output=True, text=True).stdout.strip()
        except OSError:
            running = ''
        if running and 'not found' not in running:
            raise RuntimeError('Jobs from this package are still pending or running. Retry after they have ended:\n' + running)
        names = [n for n in unfinished(work) if n not in state.get('not_submitted', {})]
        if not names:
            print('Every submitted arm is already complete; collecting again.', flush=True)
            return collect(work)
        state.setdefault('retries', []).append({'at_utc': datetime.now(timezone.utc).isoformat(), 'jobs': names})
        print('Resubmitting: ' + ', '.join(names), flush=True)
        submit_all(account, work, Path(state['python']), names, state, resume=True)


def resolve(text, work, state):
    return (text.replace('{WORK}', str(work)).replace('{STAGE}', str(work / 'stage'))
            .replace('{INPUTS}', state['inputs']).replace('{DB}', state['database']['path']))


def worker(name, work, resume=False):
    from monitoring import monitored, environment
    state_dir = work / 'state' / name
    state_dir.mkdir(parents=True, exist_ok=True)
    try:
        verify_package()
        if not SMOKE and int(os.environ.get('LSB_DJOB_NUMPROC', THREADS)) != THREADS:
            raise ValueError(f'Expected {THREADS} CPU slots, got {os.environ.get("LSB_DJOB_NUMPROC")}')
        spec = PLAN[name]
        state = read_json(work / 'submission.json')
        python = Path(state['python'])
        write_json(state_dir / 'node.json', environment())
        arms = {}
        for item in spec['arms']:
            record = state_dir / f"{item['name']}.json"
            if arm_done(work, name, item):
                arms[item['name']] = 'complete'
                continue
            out = work / item['out']
            if out.exists():
                previous = work / 'previous-attempts' / name / f"{item['name']}-{time.time_ns()}"
                previous.parent.mkdir(parents=True, exist_ok=True)
                out.rename(previous)
            env = {'PYTHONPATH': str(work / 'stage/lib'), 'PYTHONNOUSERSITE': '1'}
            command = [str(python)] + [resolve(a, work, state) for a in item['args']]
            config = {'threads': THREADS, 'sample_interval_seconds': item['interval'],
                      'memory_limit_mb': int(.9375 * THREADS * spec['memory']), 'env': env}
            started = datetime.now(timezone.utc).isoformat()
            result = monitored(command, out, item['timeout_s'], config)
            arms[item['name']] = result['status']
            write_json(record, {'status': result['status'], 'started_utc': started, 'python': str(python),
                                'monitor': str(out / 'monitor.json'), 'host': os.uname().nodename,
                                'lsf_job': os.environ.get('LSB_JOBID', '')})
            write_json(state_dir / 'arms.json', arms)
        status = 'complete' if all(v == 'complete' for v in arms.values()) and len(arms) == len(spec['arms']) else 'partial_or_failed'
        write_json(state_dir / 'status.json', {'status': status, 'arms': arms})
        return 0 if status == 'complete' else 1
    except Exception:
        error = traceback.format_exc()
        write_json(state_dir / 'status.json', {'status': 'failed', 'error': error})
        print(error, file=sys.stderr)
        return 1


KEEP_SUFFIXES = {'.json', '.csv', '.txt', '.log', '.out', '.err', '.parquet'}
SKIP_PARTS = {'env', 'env-python', 'env-uv', 'uv-cache', 'stage', 'downloads', 'previous-attempts'}
RETAIN_NAMES = {'rna_with_regulons.h5ad', 'aucell.parquet', 'cistarget_enriched.parquet'}
MAX_ARCHIVED_BYTES = 300_000_000


def collect(work):
    work.mkdir(parents=True, exist_ok=True)
    state = read_json(work / 'submission.json') if (work / 'submission.json').exists() else {}
    jobs, not_submitted = state.get('jobs', {}), state.get('not_submitted', {})
    statuses = {}
    for name in JOBS:
        path = work / 'state' / name / 'status.json'
        if path.exists():
            statuses[name] = read_json(path)
        elif name in not_submitted:
            statuses[name] = {'status': 'not_run_skipped_by_request', **not_submitted[name]}
        else:
            statuses[name] = {'status': 'no_worker_completion', 'submission': jobs.get(name, {})}
    not_run = {n: s for n, s in statuses.items() if s['status'] != 'complete'}
    lines = [f'RustScenic exact-binning reruns: {len(JOBS) - len(not_run)} of {len(JOBS)} jobs completed every arm; '
             f'{len(not_run)} did not.', '']
    lines += [f"{n}: {s['status']}" + (f" ({s.get('arms')})" if s.get('arms') else '') for n, s in not_run.items()]
    (work / 'NOT-RUN.txt').write_text('\n'.join(lines) + '\n')
    write_json(work / 'RUN-STATUS.json', {'collected_at_utc': datetime.now(timezone.utc).isoformat(), 'jobs': statuses,
                                          'status': 'complete' if not not_run else 'partial_or_failed',
                                          'not_run': {n: s['status'] for n, s in not_run.items()}})
    included, retained = [], []
    for path in sorted(work.rglob('*')):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(work)
        if relative.parts[0] in SKIP_PARTS or relative.name.startswith('SEND_BACK'):
            continue
        duplicate = ('pipeline' in relative.parts and relative.name == 'grn.parquet')  # same table as network.parquet
        large = (relative.suffix not in KEEP_SUFFIXES or relative.name in RETAIN_NAMES or duplicate
                 or (relative.parts[0] == 'preflight' and relative.suffix == '.parquet')
                 or path.stat().st_size > MAX_ARCHIVED_BYTES)
        if large:
            retained.append({'path_on_hpc': str(path), 'bytes': path.stat().st_size, 'sha256': digest(path)})
        else:
            included.append(relative)
    write_json(work / 'FULL-OUTPUTS-RETAINED-ON-HPC.json', retained)
    write_json(work / 'OUTPUT-INVENTORY.json', [{'path': str(p), 'bytes': (work / p).stat().st_size,
                                                 'sha256': digest(work / p)} for p in included])
    archive, temporary = work / 'SEND_BACK.tar.gz', work / 'SEND_BACK.tar.gz.tmp'
    for stale in work.glob('SEND_BACK.tar.gz.part*'):
        stale.unlink()
    with tarfile.open(temporary, 'w:gz', compresslevel=6) as tar:
        for name in ('START-HERE.txt', 'SHA256SUMS', 'expected-inputs.json'):
            tar.add(ROOT / name, arcname='package/' + name)
        for relative in included + [Path('RUN-STATUS.json'), Path('OUTPUT-INVENTORY.json'), Path('FULL-OUTPUTS-RETAINED-ON-HPC.json')]:
            if not str(relative).startswith('lsf/collect-'):
                tar.add(work / relative, arcname=str(relative))
    temporary.replace(archive)
    (work / 'SEND_BACK.sha256').write_text(digest(archive) + '  SEND_BACK.tar.gz\n')
    if archive.stat().st_size > 850_000_000:
        parts = []
        with archive.open('rb') as stream:
            n = 1
            while chunk := stream.read(850_000_000):
                part = work / f'SEND_BACK.tar.gz.part{n:03d}'
                part.write_bytes(chunk)
                parts.append({'name': part.name, 'bytes': len(chunk), 'sha256': digest(part)})
                n += 1
        write_json(work / 'SEND_BACK.parts.json', {'archive': archive.name, 'sha256': digest(archive), 'parts': parts})
        print(f'The archive is over 850 MB: send the {len(parts)} part files and SEND_BACK.parts.json instead.', flush=True)
    print('Collected ' + str(archive), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='action', required=True)
    for action in ('submit', 'retry'):
        s = sub.add_parser(action)
        s.add_argument('account')
        s.add_argument('base', type=Path)
        s.add_argument('work', type=Path)
    s = sub.add_parser('worker')
    s.add_argument('job', choices=JOBS)
    s.add_argument('work', type=Path)
    s.add_argument('--resume', action='store_true')
    sub.add_parser('collect').add_argument('work', type=Path)
    sub.add_parser('plan')
    a = p.parse_args()
    if a.action == 'submit':
        submit(a.account, a.base.resolve(), a.work.resolve())
    elif a.action == 'retry':
        retry(a.account, a.base.resolve(), a.work.resolve())
    elif a.action == 'worker':
        sys.exit(worker(a.job, a.work.resolve(), a.resume))
    elif a.action == 'plan':
        print(json.dumps({n: {k: v for k, v in s.items() if k != 'arms'} | {'arms': [x['name'] for x in s['arms']]}
                          for n, s in PLAN.items()}, indent=1))
    else:
        collect(a.work.resolve())
