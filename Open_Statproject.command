#!/bin/bash
# Finder launcher for the included STAT UN3108 project.
set -euo pipefail
trap 'printf "\nSetup or execution stopped. See the error above.\n" >&2' ERR

source_dir="$(cd "$(dirname "$0")" && pwd)"
source_project="$source_dir/statproject"
desktop="$HOME/Desktop"
project="$desktop/statproject"
if [[ ! -f "$source_project/main.py" ]]; then
    printf 'Extract the repository, then run this launcher from the folder containing statproject/.\n' >&2
    exit 1
fi
mkdir -p "$project"
if [[ ! "$source_project" -ef "$project" ]]; then
    cd "$source_project"
    rsync -rR --ignore-existing --exclude='.DS_Store' main.py live_draw.py live_draw.html quickdraw_cache results/seed_17 "$project/"
fi
cd "$project"
printf 'Project folder: %s\n' "$project"
if [[ "${1:-}" != --draw ]]; then
    if ! open -b com.microsoft.VSCode "$project"; then
        printf 'Could not open VS Code. To open the project manually, choose File > Open Folder in VS Code and select %s.\n' "$project"
    fi
    if [[ -f results/seed_23/demo.html ]]; then
        open "$project/results/seed_23/demo.html" || true
    elif [[ -f results/seed_17/demo.html ]]; then
        open "$project/results/seed_17/demo.html" || true
    fi
    # Preserve edits in the installed training project.
    if ! cmp -s "$source_project/main.py" "$project/main.py"; then
        printf 'Your main.py differs from the packaged copy. You can run your version from the project folder.\n'
        exit 0
    fi
fi

if [[ ! -x .venv/bin/python ]]; then
    python_bin=''
    for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
            python_bin="$(command -v "$candidate")"
            break
        fi
    done
    if [[ -z "$python_bin" ]]; then
        printf 'Training requires Python 3.10 or later. Install Python 3.12, then run this launcher again.\n' >&2
        exit 1
    fi
    "$python_bin" -m venv .venv
fi

python_bin="$project/.venv/bin/python"
if ! "$python_bin" -c 'import torch, numpy, pandas, matplotlib, PIL' 2>/dev/null; then
    "$python_bin" -m pip install torch numpy pandas matplotlib pillow
fi
if [[ "${1:-}" == --draw ]]; then
    exec "$python_bin" "$source_project/live_draw.py"
fi
# Leave the supplied seed-17 reference untouched. Reuse a completed local run.
if [[ ! -e results/seed_23 ]]; then
    printf '\nTraining both models with seed 23 on the original data split.\n'
    "$python_bin" main.py --seed 23
elif [[ ! -f results/seed_23/metrics.csv || ! -f results/seed_23/Mixed_prefixes.pt || ! -f results/seed_23/Complete_only.pt ]]; then
    printf 'The results in results/seed_23 are incomplete. To start a separate run, use .venv/bin/python main.py --seed 24.\n'
    exit 0
fi
"$python_bin" main.py --seed 23 --drawing 4831695691841536 --strokes 2
printf '\nRun complete. Results are in %s/results/seed_23\n' "$project"
