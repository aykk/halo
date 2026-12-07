"""the start-time patches' hook in every python process that starts with this folder first on PYTHONPATH, which
halo_start_patches.export_env() arranges for the engine processes a spawn start creates. this file shadows the image's
own sitecustomize (/opt/vllm_patches, Dockerfile.vllm), so it runs that one after installing the hook: the next
sitecustomize.py on sys.path, the one python would have imported without this folder.
"""

import importlib.util
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _image_sitecustomize() -> None:
    for entry in sys.path:
        try:
            folder = Path(entry or ".").resolve()
        except OSError:
            continue
        candidate = folder / "sitecustomize.py"
        if folder != _HERE and candidate.is_file():
            spec = importlib.util.spec_from_file_location("_image_sitecustomize", candidate)
            module = importlib.util.module_from_spec(spec)
            sys.modules["_image_sitecustomize"] = module
            spec.loader.exec_module(module)
            # the image's patches read sitecustomize's own names (vllm_image_identity_patch.py:23 reads _PATCHES), and
            # this module is the one sys.modules holds under that name
            globals().update({name: value for name, value in vars(module).items() if not name.startswith("__")})
            return


try:
    sys.path.insert(0, str(_HERE))
    import halo_start_patches

    halo_start_patches.install()
except Exception:  # noqa: BLE001 - a broken patch must not stop the interpreter
    print(f"HALO_START_PATCH sitecustomize failed:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
_image_sitecustomize()
