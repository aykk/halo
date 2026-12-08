"""start-time patches for the gemma 4 rollout server on the stock halo vllm 0.32.0 image (halo_start_plugin.py loads
them). HALO_START_PATCHES picks them, comma-separated, every one by default:

  fa4    flash-attention#198 (vllm #59362, upstream from vllm 0.33.0): flash_fwd_sm90.py's kernel() passes num_splits to
         BlockInfo, so hopper decode attention splits the kv. written into the image's file in the api server, before any
         engine process imports it; a file that does not look like the one #198 changed is left alone
  vocab  the sampler's gumbel sample, the sampled token's log-prob and its rank in two launches instead of three
         (halo_vocab_patch.py), applied in every engine process when vllm imports its sampler
  mlp    gemma 4's dense mlp (gate_up, gelu_tanh * up, down) as one split-k kernel set at decode batches
         (halo_dense_mlp_patch.py), applied when vllm imports its gemma4 model
  moe    the triton expert block (align, gate/up, gelu_tanh, down, slot sum) as the swarm's padded swap-ab kernels at
         decode batches (halo_moe_patch.py), applied when vllm imports its triton experts

install() puts the import hook in this process, which forked processes inherit; export_env() puts this folder first on
PYTHONPATH, where sitecustomize.py installs the hook again in spawned processes before it runs the image's own. each
step prints one HALO_START_PATCH line to stderr.
"""

import importlib
import importlib.abc
import importlib.util
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL = ("fa4", "vocab", "vocab_tp", "mlp", "moe", "gemm", "attn", "layer")
DEFAULT_PATCHES = ("fa4", "vocab", "vocab_tp", "gemm", "attn", "layer")
FA4_ANCHOR = "qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,"
# vllm module -> the patch module that changes it, per patch
HOOKS = {
    "vocab": {"vllm.v1.worker.gpu.sample.sampler": "halo_vocab_patch"},
    "vocab_tp": {"vllm.v1.worker.gpu.model_runner": "halo_vocab_tp_patch"},
    "mlp": {"vllm.model_executor.models.gemma4": "halo_dense_mlp_patch"},
    "moe": {"vllm.model_executor.layers.fused_moe.experts.triton_moe": "halo_moe_patch"},
    "gemm": {"vllm.model_executor.models.gemma4": "halo_dense_gemm_patch"},
    "attn": {
        "vllm.vllm_flash_attn.cute.interface": "halo_fa4_tile_patch",
        "vllm.v1.attention.backends.flash_attn": "halo_attn_patch",
    },
    "layer": {"vllm.model_executor.models.gemma4": "halo_gemma4_layer_patch"},
}
# a flag file: while it exists, the patches check their fused paths against stock (HALO_VOCAB_SHADOW, the first name)
SHADOW_ENV = ("HALO_START_SHADOW", "HALO_VOCAB_SHADOW")
FLAG_EVERY = 32


def say(message: str) -> None:
    print(f"HALO_START_PATCH pid {os.getpid()} {message}", file=sys.stderr, flush=True)


def chosen() -> list[str]:
    raw = os.environ.get("HALO_START_PATCHES", ",".join(DEFAULT_PATCHES))
    names = [name.strip() for name in raw.split(",") if name.strip()]
    unknown = sorted(set(names) - set(ALL))
    if unknown:
        say(f"unknown patches ignored: {unknown}")
    return [name for name in ALL if name in names]


def fa4_file() -> Path | None:
    """the image's flash_fwd_sm90.py, found without importing vllm."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent / "vllm_flash_attn" / "cute" / "flash_fwd_sm90.py"


def fa4_status(text: str) -> str:
    """unfixed when kernel()'s BlockInfo call lacks num_splits and kernel() has num_splits to pass; fixed when the
    call has it; unknown when the file does not look like the one flash-attention#198 changed."""
    start = text.find("def kernel(")
    call = text.find("BlockInfo(", start)
    anchor = text.find(FA4_ANCHOR, call)
    if min(start, call, anchor) < 0:
        return "unknown"
    line_end = text.find("\n", anchor)
    if "num_splits=" in text[line_end : text.find("\n", line_end + 1)]:
        return "fixed"
    return "unfixed" if "num_splits" in text[start:call] else "unknown"


def fa4_fixed(text: str) -> str:
    anchor = text.find(FA4_ANCHOR, text.find("BlockInfo(", text.find("def kernel(")))
    line_start = text.rfind("\n", 0, anchor) + 1
    indent = text[line_start:anchor]
    end = anchor + len(FA4_ANCHOR)
    return text[:end] + "\n" + indent + "num_splits=num_splits," + text[end:]


def apply_fa4() -> None:
    source = fa4_file()
    if source is None or not source.is_file():
        say(f"fa4 not applied: no flash_fwd_sm90.py ({source})")
        return
    try:
        text = source.read_text(encoding="utf-8")
        status = fa4_status(text)
        if status == "unfixed":
            # a whole new file swapped in, so a process reading it never sees half of one
            scratch = source.with_name(f".{source.name}.{os.getpid()}.tmp")
            scratch.write_text(fa4_fixed(text), encoding="utf-8")
            os.replace(scratch, source)
            say(f"fa4 applied to {source}")
        else:
            say(f"fa4 not applied: the file is {status} ({source})")
    except OSError as error:
        say(f"fa4 not applied: {error}")


def disable_compile_cache() -> None:
    """vllm keys its torch.compile cache on the model's own source, not on a patch's: a cache an unpatched start left
    on disk would replay stock's mlp and skip the patch without a word (bundle-c, HF 6b168773: p-all3 ran at p-all's
    speed and never called the fused path). so a start with the mlp patch compiles afresh."""
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    say("VLLM_DISABLE_COMPILE_CACHE=1, so no cached stock graph replaces a patched forward")


def run_patch(patch: str, module) -> None:
    try:
        importlib.import_module(patch).apply(module)
        say(f"{patch} applied to {module.__name__}")
    except Exception:  # noqa: BLE001 - a broken patch must leave vllm running stock
        say(f"{patch} failed, {module.__name__} stays stock:\n{traceback.format_exc()}")


class PatchOnImport(importlib.abc.MetaPathFinder):
    """run each patch module's apply(module) right after vllm executes the module it targets."""

    def __init__(self, patches: dict[str, list[str]]):
        self.pending = {target: list(names) for target, names in patches.items()}
        self.resolving: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        patches = self.pending.get(fullname)
        if not patches or fullname in self.resolving:
            return None
        self.resolving.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self.resolving.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            pending = self.pending.pop(fullname, None)
            if pending is not None:
                for patch in pending:
                    run_patch(patch, module)

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def install() -> None:
    """the import hooks of the chosen patches, once per process."""
    if getattr(sys, "_halo_start_patches", False):
        return
    sys._halo_start_patches = True  # type: ignore[attr-defined]
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    hooks: dict[str, list[str]] = {}
    for name in chosen():
        for target, patch in HOOKS.get(name, {}).items():
            hooks.setdefault(target, []).append(patch)
    for target in [target for target in hooks if target in sys.modules]:
        for patch in hooks.pop(target):
            run_patch(patch, sys.modules[target])
    if hooks:
        sys.meta_path.insert(0, PatchOnImport(hooks))


def shadow_flag() -> str | None:
    return next((os.environ[name] for name in SHADOW_ENV if os.environ.get(name)), None)


def shadow_on(shadow: dict, calls: int, report) -> bool:
    """whether the shadow flag file exists, looked up every FLAG_EVERY calls of a patch; its report once more when the
    file goes."""
    flag = shadow_flag()
    if flag and calls % FLAG_EVERY == 1:
        was, shadow["on"] = shadow["on"], os.path.exists(flag)
        if was and not shadow["on"]:
            report()
    return shadow["on"]


def export_env() -> None:
    """the engine processes this one starts: this folder first on PYTHONPATH, the chosen patches named."""
    entries = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry and entry != str(HERE)]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE), *entries])
    os.environ["HALO_START_PATCHES"] = ",".join(chosen())
