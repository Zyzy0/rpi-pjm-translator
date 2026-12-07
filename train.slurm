#!/bin/bash
#SBATCH --job-name=pjm-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || $# -lt 1 ]]; then
    printf 'Użycie: sbatch --account=KONTO --partition=PARTYCJA train.slurm one|group|all [opcje treningu]\n' >&2
    exit 2
fi

case "$1" in
    one|group|all)
        training_command=$1
        shift
        ;;
    *)
        training_command=one
        set -- --model "$@"
        ;;
esac

cd "${SLURM_SUBMIT_DIR:?Brak katalogu zgłoszenia zadania}"
if [[ ! -e .git || ! -f train.slurm ]]; then
    printf 'Zgłoś zadanie z katalogu sklonowanego repozytorium zawierającego train.slurm.\n' >&2
    exit 2
fi
GIT_TERMINAL_PROMPT=0 git pull --ff-only

if [[ ! -f train_models.py || ! -f pyproject.toml ]]; then
    printf 'W zaktualizowanym repozytorium brakuje train_models.py lub pyproject.toml.\n' >&2
    exit 2
fi

python_version=${PJM_PYTHON:-3.13}
torch_backend=${PJM_TORCH_BACKEND:-auto}
state_dir=${PJM_STATE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/rpi-pjm-translator}
extra_packages=(pillow matplotlib)
driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)

environment_key=$(
    {
        git hash-object pyproject.toml
        uname -m
        printf '%s\n' "${SLURM_JOB_PARTITION:-}" "$driver_version" "$python_version" \
            "$torch_backend" "${extra_packages[@]}"
    } | git hash-object --stdin
)
venv_dir="$state_dir/venvs/$environment_key"
python_bin="$venv_dir/bin/python"
mkdir -p "$state_dir/venvs"

(
    flock -x 9
    export PATH="$PATH:$HOME/.local/bin:$state_dir/bin"
    if ! command -v uv >/dev/null 2>&1; then
        export UV_INSTALL_DIR="$state_dir/bin"
        export UV_NO_MODIFY_PATH=1
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL https://astral.sh/uv/install.sh | sh
        else
            wget -qO- https://astral.sh/uv/install.sh | sh
        fi
    fi

    if [[ ! -x "$python_bin" ]]; then
        uv venv --clear --python "$python_version" "$venv_dir"
    fi
    uv pip install --python "$python_bin" --torch-backend "$torch_backend" \
        --requirements pyproject.toml "${extra_packages[@]}"
    uv pip check --python "$python_bin"
) 9>"$state_dir/setup.lock"

"$python_bin" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch nie widzi przydzielonego GPU. Sprawdź sterownik i wariant CUDA.")

torch.ones(1, device="cuda").add_(1)
torch.cuda.synchronize()
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name(0)}")
PY

"$python_bin" -u train_models.py "$training_command" \
    --workers "${SLURM_CPUS_PER_TASK:-1}" --output-dir "runs/slurm-$SLURM_JOB_ID" "$@"
