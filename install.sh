#!/usr/bin/env bash
# install.sh — set up a conda environment for sdf_pytools.
#
# Usage:
#   ./install.sh [TARGET] [OPTIONS]
#
# Target (pick at most one; default is the env named "sdf_pytools"):
#   --env NAME      Use the conda env called NAME
#   --prefix PATH   Use the conda env at PATH
#   --current       Use the active conda env ($CONDA_PREFIX)
#   --allow-base    Allow the target to be the conda base env
#
# Options:
#   (none)          Print the target env's status and exit
#   --create-env    Create the env with Python 3.12, RDKit 2026.03.3, numpy, and pytest,
#                   then install the sdf_pytools commands
#   --core          Install RDKit, numpy, and pytest into an existing env, then install
#                   the sdf_pytools commands
#   --tools         Install only the sdf_pytools commands (pip install -e .) into the env
#   --pin-rdkit     With --core, replace an existing RDKit with version 2026.03.3
#
# Examples:
#   ./install.sh --create-env                # new "sdf_pytools" env
#   ./install.sh --env myenv --core          # add to an existing env
#   ./install.sh --current --core            # add to the active env
#   ./install.sh --env myenv --tools         # just put the commands in myenv's bin/
#
# The commands (sdf_sorter, sdf2tab, ...) are installed in editable mode, so they
# run the scripts in src/ directly and pick up edits without reinstalling.

set -euo pipefail

DEFAULT_ENV_NAME="sdf_pytools"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_VERSION="3.12"
RDKIT_VERSION="2026.03.3"

# Set by argument parsing / resolve_prefix
TARGET_MODE="name"      # name | prefix | current
TARGET_NAME="$DEFAULT_ENV_NAME"
TARGET_PATH=""
ALLOW_BASE=0
PIN_RDKIT=0
ENV_PREFIX=""

# ── helpers ───────────────────────────────────────────────────────────────────

die() { echo "ERROR: $*" >&2; exit 1; }

require_conda() {
    command -v conda &>/dev/null || die "conda not found. Install Miniconda: https://docs.conda.io/en/latest/miniconda.html"
}

conda_root() {
    conda info --base
}

lookup_env_by_name() {
    # Print the prefix of the conda env called $1, or nothing if there is none.
    # Reads `conda info --json`, so envs in any envs_dirs location are found.
    conda info --json | "$(conda_root)/bin/python" -c '
import json, os, sys
name = sys.argv[1]
info = json.load(sys.stdin)
root = info["root_prefix"]
if name == "base":
    print(root)
    sys.exit()
for prefix in info.get("envs", []):
    if prefix != root and os.path.basename(prefix) == name:
        print(prefix)
        break
' "$1"
}

resolve_prefix() {
    # Set ENV_PREFIX from the target flags. ENV_PREFIX stays empty when a named
    # env does not exist yet (so --create-env can make it).
    case "$TARGET_MODE" in
        current)
            [[ -n "${CONDA_PREFIX:-}" ]] || die "--current given but no conda env is active."
            ENV_PREFIX="$CONDA_PREFIX"
            ;;
        prefix)
            if [[ -d "$TARGET_PATH" ]]; then
                ENV_PREFIX="$(cd "$TARGET_PATH" && pwd -P)"
            else
                ENV_PREFIX="$TARGET_PATH"
            fi
            ;;
        name)
            ENV_PREFIX="$(lookup_env_by_name "$TARGET_NAME")"
            ;;
    esac

    if [[ -n "$ENV_PREFIX" && $ALLOW_BASE -eq 0 ]]; then
        local root
        root="$(cd "$(conda_root)" && pwd -P)"
        if [[ -d "$ENV_PREFIX" && "$(cd "$ENV_PREFIX" && pwd -P)" == "$root" ]]; then
            die "Target is the conda base env. Pass --allow-base if you really want to install there."
        fi
    fi
}

target_label() {
    case "$TARGET_MODE" in
        name)    echo "'$TARGET_NAME'" ;;
        *)       echo "${ENV_PREFIX:-$TARGET_PATH}" ;;
    esac
}

activate_hint() {
    if [[ "$TARGET_MODE" == "name" ]]; then
        echo "conda activate $TARGET_NAME"
    else
        echo "conda activate $ENV_PREFIX"
    fi
}

target_flag_hint() {
    case "$TARGET_MODE" in
        name)    [[ "$TARGET_NAME" == "$DEFAULT_ENV_NAME" ]] && echo "" || echo " --env $TARGET_NAME" ;;
        prefix)  echo " --prefix $TARGET_PATH" ;;
        current) echo " --current" ;;
    esac
}

env_exists() {
    [[ -n "$ENV_PREFIX" && -d "$ENV_PREFIX/conda-meta" ]]
}

require_env() {
    env_exists && return
    local t
    t="$(target_flag_hint)"
    die "Conda env $(target_label) not found. Create it with: ./install.sh$t --create-env"
}

run_in_env() {
    # Run the target env's Python directly.
    # Avoids conda run PATH-resolution bugs when another env is active.
    "$ENV_PREFIX/bin/python" "$@"
}

pip_in_env() {
    # python -m pip guarantees pip matches the env's Python.
    run_in_env -m pip "$@"
}

env_python_version() {
    run_in_env -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>/dev/null || echo "unknown"
}

env_rdkit_version() {
    run_in_env -c "import rdkit; print(rdkit.__version__)" 2>/dev/null || true
}

ensure_pip() {
    run_in_env -m pip --version &>/dev/null && return
    echo "pip not found in $ENV_PREFIX — installing it with conda ..."
    conda install -p "$ENV_PREFIX" pip -c conda-forge -y
}

announce_target() {
    echo "Target env: $ENV_PREFIX (Python $(env_python_version))"
}

# ── status ────────────────────────────────────────────────────────────────────

status_check() {
    echo "=== sdf_pytools environment status ==="

    if ! env_exists; then
        local t
        t="$(target_flag_hint)"
        echo "  Conda env $(target_label): NOT FOUND"
        echo "  Create it:        ./install.sh$t --create-env"
        echo "  Or use another:   ./install.sh --env NAME --core"
        return
    fi

    local py_ver
    py_ver="$(env_python_version)"
    echo "  Conda env: $ENV_PREFIX  (Python $py_ver)"
    if [[ -x "$ENV_PREFIX/bin/sdf_sorter" ]]; then
        echo "  sdf_pytools commands: installed"
    else
        echo "  sdf_pytools commands: NOT INSTALLED  (./install.sh$(target_flag_hint) --tools)"
    fi
    echo ""
    local rdkit_ver
    rdkit_ver="$(env_rdkit_version)"
    echo "  RDKit: ${rdkit_ver:-NOT INSTALLED  (./install.sh$(target_flag_hint) --core)}"
}

# ── environment creation ──────────────────────────────────────────────────────

create_env() {
    [[ "$TARGET_MODE" == "current" ]] && die "--create-env can't be used with --current. Use --env NAME or --prefix PATH."

    if env_exists; then
        echo "Conda env $(target_label) already exists — skipping creation."
        echo "To add the core packages to it instead:  ./install.sh$(target_flag_hint) --core"
    else
        local -a where
        if [[ "$TARGET_MODE" == "prefix" ]]; then
            where=(-p "$TARGET_PATH")
        else
            where=(-n "$TARGET_NAME")
        fi
        echo "Creating conda env $(target_label) (Python $PYTHON_VERSION, RDKit $RDKIT_VERSION) ..."
        conda create "${where[@]}" \
            python="$PYTHON_VERSION" \
            "rdkit=$RDKIT_VERSION" \
            numpy \
            pytest \
            -c conda-forge -y
        resolve_prefix
        env_exists || die "Created the env, but couldn't find it afterwards."
        echo "Created $(target_label)."
        install_tools
    fi

    echo ""
    echo "Activate with:  $(activate_hint)"
}

install_core() {
    require_env
    announce_target
    local rdkit_spec="rdkit=$RDKIT_VERSION"
    local have
    have="$(env_rdkit_version)"
    if [[ -n "$have" && "$have" != "$RDKIT_VERSION" ]]; then
        if [[ $PIN_RDKIT -eq 1 ]]; then
            echo "Replacing RDKit $have with $RDKIT_VERSION (--pin-rdkit)."
        else
            echo "WARNING: env has RDKit $have; sdf_pytools is tested with $RDKIT_VERSION."
            echo "         Keeping $have. Pass --pin-rdkit to replace it."
            rdkit_spec="rdkit"
        fi
    fi
    echo "Installing core packages ($rdkit_spec, numpy, pytest) ..."
    conda install -p "$ENV_PREFIX" "$rdkit_spec" numpy pytest -c conda-forge -y
    install_tools
}

install_tools() {
    # Editable install: the commands in the env's bin/ run the scripts in src/.
    require_env
    ensure_pip
    echo "Installing sdf_pytools commands (pip install -e $REPO_DIR) ..."
    pip_in_env install -e "$REPO_DIR"
    echo "sdf_pytools commands installed in $ENV_PREFIX/bin"
}

# ── main ──────────────────────────────────────────────────────────────────────

ACTIONS=()
target_flags=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env)
            [[ $# -ge 2 && -n "$2" ]] || die "--env needs a name."
            TARGET_MODE="name"; TARGET_NAME="$2"; target_flags=$((target_flags + 1)); shift ;;
        --prefix)
            [[ $# -ge 2 && -n "$2" ]] || die "--prefix needs a path."
            TARGET_MODE="prefix"; TARGET_PATH="$2"; target_flags=$((target_flags + 1)); shift ;;
        --current)
            TARGET_MODE="current"; target_flags=$((target_flags + 1)) ;;
        --allow-base)  ALLOW_BASE=1 ;;
        --pin-rdkit)   PIN_RDKIT=1 ;;
        --create-env|--core|--tools)
            ACTIONS+=("$1") ;;
        --help|-h)
            # Print the header comment block
            awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
            exit 0
            ;;
        *)
            die "Unknown option: $1. Run './install.sh --help' for usage."
            ;;
    esac
    shift
done

[[ $target_flags -le 1 ]] || die "Use only one of --env, --prefix, --current."

require_conda
resolve_prefix

if [[ ${#ACTIONS[@]} -eq 0 ]]; then
    status_check
    echo ""
    echo "Run './install.sh --help' for usage."
    exit 0
fi

for action in "${ACTIONS[@]}"; do
    case "$action" in
        --create-env)  create_env      ;;
        --core)        install_core    ;;
        --tools)       install_tools   ;;
    esac
done

echo ""
status_check
