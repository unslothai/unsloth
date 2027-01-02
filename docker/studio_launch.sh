#!/usr/bin/env bash
# Default CMD of the full Unsloth image (Dockerfile.studio).
set -euo pipefail

export JUPYTER_PORT="${JUPYTER_PORT:-8888}"
export UNSLOTH_STUDIO_PORT="${UNSLOTH_STUDIO_PORT:-8000}"
# max five significant digits, else bash arithmetic wraps 18446744073709551617 to 1
if ! [[ "$UNSLOTH_STUDIO_PORT" =~ ^0*[0-9]{1,5}$ ]] || (( 10#$UNSLOTH_STUDIO_PORT < 1 || 10#$UNSLOTH_STUDIO_PORT > 65535 )); then
    printf "\033[1;31mERROR:\033[0m UNSLOTH_STUDIO_PORT=%s is not a port number (1-65535).\n" "$UNSLOTH_STUDIO_PORT" >&2
    exit 1
fi
UNSLOTH_STUDIO_PORT=$(( 10#$UNSLOTH_STUDIO_PORT ))
if [[ -n "${SSH_KEY:-${PUBLIC_KEY:-}}" ]] && (( UNSLOTH_STUDIO_PORT == 22 )); then
    printf "\033[1;31mERROR:\033[0m UNSLOTH_STUDIO_PORT=22 is sshd's port inside the container when SSH_KEY or PUBLIC_KEY is set.\n" >&2
    exit 1
fi
# JupyterLab binds first, so Studio would silently move; compare ports like traitlets' int().
jupyter_port_digits="${JUPYTER_PORT//[[:space:]_]/}"
jupyter_port_digits="${jupyter_port_digits#+}"
if [[ "$jupyter_port_digits" =~ ^[0-9]+$ ]] && (( 10#$jupyter_port_digits == UNSLOTH_STUDIO_PORT )); then
    printf "\033[1;31mERROR:\033[0m JUPYTER_PORT=%s is Unsloth Studio's port inside the container (UNSLOTH_STUDIO_PORT).\n" "$UNSLOTH_STUDIO_PORT" >&2
    printf "       Leave JupyterLab on 8888 and map the host side instead: -p 9000:8888\n" >&2
    exit 1
fi
export UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S="${UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S:-120}"
if ! [[ "$UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S" =~ ^[0-9]+$ ]]; then
    printf "\033[1;31mERROR:\033[0m UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S=%s is not a number of seconds.\n" "$UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S" >&2
    exit 1
fi
export UNSLOTH_STUDIO_STOP_WAIT_S=$(( 10#$UNSLOTH_STUDIO_SHUTDOWN_STOP_TIMEOUT_S + 30 ))
# tests run this on the host; all below writes /etc/profile.d, /root/.jupyter, /workspace
[[ "${UNSLOTH_STUDIO_LAUNCH_CHECK_ONLY:-0}" == 1 ]] && exit 0
export UNSLOTH_STUDIO_HOME="${UNSLOTH_STUDIO_HOME:-/opt/unsloth-studio}"
export UNSLOTH_JUPYTER_CLOUDFLARE="${UNSLOTH_JUPYTER_CLOUDFLARE:-0}"

# Keep Lab preferences (including autosave) with the notebooks on replacement.
# Leave an existing settings mount and the server's own config alone.
if [[ ! -d /root/.jupyter/lab/user-settings ]]; then
    export JUPYTERLAB_SETTINGS_DIR="${JUPYTERLAB_SETTINGS_DIR:-/workspace/.jupyterlab-settings}"
fi

# Login shells lack docker run -e vars; no secrets; quote values: shells source it.
python - > /etc/profile.d/unsloth_env.sh <<'PY' || true
import os, re, shlex
keep   = re.compile(r"^(HF_|CUDA_|NCCL_|HSA_|HIP_|ROCM_|ROCR_|ROCBLAS_|JUPYTER_|UNSLOTH_|WANDB_|TRITON_)|^PATH$")
secret = re.compile(r"(_TOKEN|_API_KEY|_PASSWORD|_SECRET|_LICENSE)$")
for key, value in sorted(os.environ.items()):
    if keep.search(key) and not secret.search(key):
        print(f"export {key}={shlex.quote(value)}")
PY

# Never store plaintext or use a fixed default password.
JUPYTER_CONFIG_DIR=/root/.jupyter
JUPYTER_NOTE="password from JUPYTER_PASSWORD env"
if [[ -f "${JUPYTER_CONFIG_DIR}/jupyter_lab_config.py" ]]; then
    JUPYTER_NOTE="existing jupyter config reused"
else
    if [[ -z "${JUPYTER_PASSWORD:-}" ]]; then
        JUPYTER_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(12))')"
        JUPYTER_NOTE="generated password: ${JUPYTER_PASSWORD}"
    fi
    export JUPYTER_PASSWORD
    mkdir -p "${JUPYTER_CONFIG_DIR}"
    HASH=$(python - <<PY
from jupyter_server.auth import passwd
import os
print(passwd(os.environ["JUPYTER_PASSWORD"]))
PY
)
    cat > "${JUPYTER_CONFIG_DIR}/jupyter_lab_config.py" <<EOF
c.ServerApp.ip = "0.0.0.0"
c.ServerApp.open_browser = False
c.ServerApp.root_dir = "/workspace"
c.PasswordIdentityProvider.hashed_password = "${HASH}"
EOF
    # mirror unsloth_sync_notebooks.sh gating, or the view points at a missing dir
    _root_dir="/workspace"
    _view_dir="${UNSLOTH_NOTEBOOKS_VIEW_DIR:-/workspace/Unsloth Notebooks}"
    if [[ "${UNSLOTH_SKIP_NOTEBOOK_VIEW:-0}" != "1" \
          && "${UNSLOTH_SKIP_NOTEBOOK_SYNC:-0}" != "1" \
          && "${_view_dir}" == "${_root_dir}/"* ]]; then
        _view_rel="${_view_dir#${_root_dir}/}"
        UNSLOTH_VIEW_REL="${_view_rel}" UNSLOTH_VIEW_DIR="${_view_dir}" \
        python - >> "${JUPYTER_CONFIG_DIR}/jupyter_lab_config.py" <<'PY'
import os
import urllib.parse
rel  = os.environ["UNSLOTH_VIEW_REL"]
view = os.environ["UNSLOTH_VIEW_DIR"]
# default_url is a URL, not a path: the default view directory has a space in it,
# and unencoded it lands in the banner Jupyter prints as
# "http://host:8888/lab/tree/Unsloth Notebooks", which is not copy-pasteable and
# is not a legal request target. Measured: curl refuses the raw form outright and
# gets 302 from the encoded one. quote() leaves "/" alone, so subdirectories keep working.
url = "/lab/tree/" + urllib.parse.quote(rel)
print(f"c.ServerApp.default_url = {url!r}")
print(f"c.LabApp.default_url = {url!r}")
print(f"c.ServerApp.preferred_dir = {view!r}")
PY
    fi
fi

PUBLIC_SSH_KEY="${SSH_KEY:-${PUBLIC_KEY:-}}"
export UNSLOTH_ENABLE_SSHD=false
if [[ -n "${PUBLIC_SSH_KEY}" ]] && command -v sshd >/dev/null 2>&1; then
    mkdir -p /root/.ssh && chmod 700 /root/.ssh
    echo "${PUBLIC_SSH_KEY}" > /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    ssh-keygen -A
    mkdir -p /run/sshd
    export UNSLOTH_ENABLE_SSHD=true
fi

mkdir -p /workspace

# AGPLv3: refuse to start if attribution is stripped.
if [[ "${UNSLOTH_SKIP_BRANDING_CHECK:-0}" != "1" ]]; then
    if ! /opt/unsloth-venv/bin/python -m unsloth_branding --verify; then
        echo "Refusing to start the container." >&2
        exit 1
    fi
fi

JUPYTER_NOTE_FILE="${UNSLOTH_JUPYTER_NOTE_FILE:-/run/unsloth/jupyter-note}"
rm -f "$JUPYTER_NOTE_FILE"
mkdir -p "$(dirname "$JUPYTER_NOTE_FILE")"
(umask 077 && printf '%s' "$JUPYTER_NOTE" > "$JUPYTER_NOTE_FILE")
unset JUPYTER_PASSWORD
# UNSLOTH_STUDIO_PASSWORD only sets the initial password (exit 1 if given later): root-only file, never supervisord's env.
INITIAL_FILE="${UNSLOTH_STUDIO_INITIAL_PASSWORD_FILE:-/run/unsloth/studio-initial-password}"
rm -f "$INITIAL_FILE"
if unsloth-studio-run --stored; then
    STUDIO_NOTE="user unsloth, password set on an earlier boot"
    UNSLOTH_STUDIO_PASSWORD_STATE=stored
elif [[ -n "${UNSLOTH_STUDIO_PASSWORD:-}" ]]; then
    mkdir -p "$(dirname "$INITIAL_FILE")"
    (umask 077 && printf '%s' "$UNSLOTH_STUDIO_PASSWORD" > "$INITIAL_FILE")
    STUDIO_NOTE="user unsloth, password from UNSLOTH_STUDIO_PASSWORD env"
    UNSLOTH_STUDIO_PASSWORD_STATE=initial
else
    STUDIO_NOTE="user unsloth, generated password printed below once Unsloth Studio is up"
    UNSLOTH_STUDIO_PASSWORD_STATE=generated
fi
unset UNSLOTH_STUDIO_PASSWORD
export UNSLOTH_STUDIO_PASSWORD_STATE
_studio_scheme=http
[[ -n "${UNSLOTH_STUDIO_SSL_CERTFILE:-}" && -n "${UNSLOTH_STUDIO_SSL_KEYFILE:-}" ]] && _studio_scheme=https
echo "Unsloth Studio  -> ${_studio_scheme}://localhost:${UNSLOTH_STUDIO_PORT}   (${STUDIO_NOTE})"
echo "JupyterLab      -> http://localhost:${JUPYTER_PORT}   (${JUPYTER_NOTE})"
if [[ "${UNSLOTH_JUPYTER_CLOUDFLARE}" == "1" ]]; then
    echo "JupyterLab tunnel-> enabled; public trycloudflare URL appears below once it is up"
else
    echo "JupyterLab tunnel-> off (set UNSLOTH_JUPYTER_CLOUDFLARE=1 for a public link)"
fi
if [[ "${UNSLOTH_ENABLE_SSHD}" == "true" ]]; then
    echo "sshd            -> port 22 (key-only)"
fi

exec supervisord -c /etc/supervisor/supervisord.conf
