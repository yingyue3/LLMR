# Isaac Lab Environment Setup (Compute Canada)

These notes capture the steps that worked to produce a usable `isaacsim`/`isaaclab` install inside a Compute Canada login node, where the default Python tooling is heavily customised.

The recipe assumes:

- You are on a **StdEnv/2023** image (the default on recent clusters).
- CUDA 12.x drivers are already available on the host.
- Network access is permitted from the login node (needed for NVIDIA’s PyPI mirror and PyTorch wheels).

Everything below happens in your project directory, e.g. `~/scratch/LLMR`.

---

## 1. One‑time prerequisites

```bash
# Optional but recommended: grab the uv launcher so we can build clean venvs
curl -LsSf https://astral.sh/uv/install.sh | sh

# Make sure ~/.local/bin is ahead of compute canada’s injected paths
export PATH="$HOME/.local/bin:$PATH"
```

Compute Canada injects a pip configuration that pins custom wheels and disables manylinux support.  
To avoid surprise resolver failures, set:

```bash
export PIP_CONFIG_FILE=/dev/null
```

You can add that line to your shell rc if you plan to do this frequently.

---

## 2. Create and activate a Python 3.11 environment

Isaac Sim 5.1 requires Python 3.11 exactly.

```bash
# Create the venv (installs CPython 3.11.19 in ~/.local/share/uv if needed)
uv venv --python 3.11 ~/llmr

source ~/llmr/bin/activate
python --version    # expected: Python 3.11.x
```

If you prefer plain `python3.11 -m venv`, that works too—just ensure `python --version` inside the venv reports 3.11.

Install wheel/pip tooling:

```bash
python -m ensurepip --upgrade
pip install --upgrade pip setuptools wheel
```

---

## 3. Restore manylinux wheel compatibility

Because `/cvmfs/soft.computecanada.ca/custom/python/site-packages/_manylinux.py` forces `False`, pip would try compiling NumPy/SciPy from source.  
Drop in a tiny override inside the venv so we can consume upstream wheels:

```bash
cat <<'PY' > "$VIRTUAL_ENV/lib/python3.11/site-packages/sitecustomize.py"
import sys

_SHARED = "/cvmfs/soft.computecanada.ca/custom/python/site-packages"
if _SHARED in sys.path:
    # keep the shared path, but make sure it’s searched last
    sys.path = [p for p in sys.path if p != _SHARED]
    sys.path.append(_SHARED)

if "_manylinux" in sys.modules:
    sys.modules.pop("_manylinux")
PY

cat <<'PY' > "$VIRTUAL_ENV/lib/python3.11/site-packages/_manylinux.py"
"""Enable manylinux wheels inside this virtualenv."""

def manylinux_compatible(*_args, **_kwargs):
    return True

manylinux1_compatible = True
manylinux2010_compatible = True
manylinux2014_compatible = True
PY
```

Re-open the shell (or `deactivate && source ~/llmr/bin/activate`) so the override loads on the next Python start.

---

## 4. Install core numeric stack and CUDA PyTorch

NVIDIA’s Isaac wheels expect NumPy 1.26 and SciPy 1.15; install the matching binaries:

```bash
pip install --force-reinstall --no-deps numpy==1.26.0 scipy==1.15.3
```

Next, pull CUDA 12.8 builds of PyTorch and torchvision:

```bash
pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
```

---

## 5. Install Isaac Sim 5.1 and Isaac Lab 2.3

Accept the Omniverse EULA up front if you plan to script Isaac (optional but convenient):

```bash
export ISAAC_ACCEPT_EULA=YES
```

Now install the full metapackages from NVIDIA’s wheel index:

```bash
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install "isaaclab[isaacsim,all]==2.3.0" --extra-index-url https://pypi.nvidia.com
```

These pulls a large dependency set (several GB). Expect a few minutes on a typical login node.

---

## 6. Post-install sanity checks

```bash
python -c "from importlib.metadata import version; print('isaacsim', version('isaacsim'))"
python -c "from importlib.metadata import version; print('isaaclab', version('isaaclab'))"
```

You can generate VS Code helper settings or run sample scripts; for example, to create a blank kit session from Isaac Lab:

```bash
cd "$VIRTUAL_ENV/lib/python3.11/site-packages/isaaclab"
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --headless
```

If you see an interactive EULA prompt, set `ISAAC_ACCEPT_EULA=YES` before launching.

---

## 7. Optional cleanups

- `pip check` may warn that `metaworld` needs `mujoco` and `genai` needs `ipython`. Install those packages if your workflow requires them.
- After the huge downloads, you can reclaim cache space with `pip cache purge`.
- If you create other projects, reuse the same approach: new venv, drop in `sitecustomize.py` + `_manylinux.py`, then install the packages you need.

---

### Quick command summary

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export PIP_CONFIG_FILE=/dev/null

uv venv --python 3.11 ~/llmr
source ~/llmr/bin/activate
python -m ensurepip --upgrade
pip install --upgrade pip setuptools wheel

# install manylinux overrides (see section 3)
# ...

pip install --force-reinstall --no-deps numpy==1.26.0 scipy==1.15.3
pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

export ISAAC_ACCEPT_EULA=YES
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install "isaaclab[isaacsim,all]==2.3.0" --extra-index-url https://pypi.nvidia.com
```

You now have a Compute Canada–friendly Isaac Lab environment rooted at `~/llmr`.
