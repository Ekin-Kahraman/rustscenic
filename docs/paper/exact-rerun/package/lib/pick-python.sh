# Sourced by start.sh, retry.sh and collect.sh: the bundled standalone CPython 3.11.8 (SHA-256 checked), unpacked into
# work/env-python, runs the launcher. The science environment is built later by orchestrate.py under work/env.
pick_python() {
  local work=$1 root=$2
  local key=${RERUN_ENV_PLATFORM:-linux-x86_64} file sha tarball actual
  if [[ -n "${RUSTSCENIC_LAUNCHER_PYTHON:-}" ]]; then printf '%s\n' "$RUSTSCENIC_LAUNCHER_PYTHON"; return 0; fi
  read -r _ file sha < <(grep "^$key"$'\t' "$root/resources/env/python-builds.tsv")
  tarball=${RERUN_PYTHON_TARBALL:-$root/resources/env/$file}
  if command -v sha256sum >/dev/null 2>&1; then actual=$(sha256sum "$tarball" | cut -d' ' -f1); else actual=$(shasum -a 256 "$tarball" | cut -d' ' -f1); fi
  if [[ "$actual" != "$sha" ]]; then
    echo "The bundled Python build $tarball does not match its SHA-256; extract a fresh copy of the ZIP." >&2
    return 1
  fi
  if [[ ! -x "$work/env-python/python/bin/python3.11" ]]; then
    mkdir -p "$work/env-python.partial" && tar -xzf "$tarball" -C "$work/env-python.partial" && mv "$work/env-python.partial" "$work/env-python"
  fi
  printf '%s\n' "$work/env-python/python/bin/python3.11"
}
