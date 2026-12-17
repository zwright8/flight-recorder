# Sourced by the offline entry points. Keep the minimum in sync with pyproject.toml.
_flightrecorder_supported_python() {
  command -v -- "$1" >/dev/null 2>&1 &&
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

select_flightrecorder_python() {
  local candidate
  if [[ -n "${PYTHON:-}" ]]; then
    if ! _flightrecorder_supported_python "$PYTHON"; then
      printf '%s\n' 'PYTHON must name a working Python 3.11 or newer interpreter.' >&2
      return 2
    fi
    export PYTHON
    return
  fi

  for candidate in python python3.11 python3 python3.12 python3.13; do
    if _flightrecorder_supported_python "$candidate"; then
      export PYTHON="$candidate"
      return
    fi
  done
  printf '%s\n' 'Python 3.11 or newer is required. Set PYTHON to its executable.' >&2
  return 2
}
