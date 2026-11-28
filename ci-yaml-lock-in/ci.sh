#!/bin/sh
# The whole pipeline lives here. Every CI file in pipelines/thin calls `sh ci.sh <step>`,
# so the commands below are the part of the pipeline that is identical on every provider.
# POSIX sh and the Python standard library only: the stock python images can run it as is.
set -eu

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
BIN="$VENV/bin"

setup() {
  [ -x "$BIN/python" ] || "$PYTHON" -m venv "$VENV"
  "$BIN/python" -m pip install --quiet --upgrade pip
  "$BIN/python" -m pip install --quiet -r requirements-dev.txt -e .
}

lint() {
  setup
  "$BIN/ruff" check src tests
  "$BIN/ruff" format --check src tests
}

test_unit() {
  setup
  "$BIN/pytest" -q --junitxml=reports/junit.xml
}

integration() {
  setup
  "$BIN/python" -m pip install --quiet -e '.[db]'
  "$BIN/pytest" -q -m integration --junitxml=reports/junit-integration.xml
}

build() {
  setup
  rm -rf dist
  "$BIN/python" -m build --outdir dist
  "$BIN/twine" check dist/*
}

# Uploads only when a token is present; otherwise checks the package and says so.
release() {
  setup
  if [ -z "${PYPI_TOKEN:-}" ]; then
    echo "PYPI_TOKEN not set: dry run, nothing uploaded"
    "$BIN/twine" check dist/*
  else
    TWINE_USERNAME=__token__ TWINE_PASSWORD="$PYPI_TOKEN" \
      "$BIN/twine" upload --repository-url "${PYPI_URL:-https://test.pypi.org/legacy/}" dist/*
  fi
}

case "${1:-ci}" in
  setup) setup ;;
  lint) lint ;;
  test) test_unit ;;
  integration) integration ;;
  build) build ;;
  release) release ;;
  ci) lint; test_unit; build ;;
  *) echo "usage: sh ci.sh {setup|lint|test|integration|build|release|ci}" >&2; exit 2 ;;
esac
