#!/usr/bin/env bash

set -e

folder="fd2bec"

echo "1) Removing trailing whitespace from all Python files..."
find fd2bec tests -name "*.py" -exec sed -i 's/[ \t]*$//' {} +

# Ruff's "I" rule (see [tool.ruff.lint] in pyproject.toml) already sorts imports,
# and Black is the only formatter: running isort and "ruff format" as well could
# make the tools undo each other's changes.
echo "2) Running Ruff (lint + import sorting + auto-fix)..."
ruff check ${folder} --fix

echo "3) Running Black..."
black ${folder}

echo "4) Fixing end-of-file issues..."
pre-commit run end-of-file-fixer --all-files

echo "5) Fixing trailing whitespace..."
pre-commit run trailing-whitespace --files $(git ls-files '*.py')

# echo "8) Running Pylint with specific checks disabled..."
# pylint  fd2bec \
# --disable=invalid-name \
# --disable=missing-function-docstring \
# --disable=missing-module-docstring  \
# --disable=too-many-locals \
# --disable=too-many-statements

# echo "9) Running Pytest with coverage report..."
# pytest --cov=fd2bec --cov-report=term-missing

echo "✅ All formatting complete!"
