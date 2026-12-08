"""entry of the start-time patches (halo_start_patches.py), loaded by vllm as a reasoning-parser plugin:
`vllm serve ... --reasoning-parser-plugin /path/to/halo_start_plugin.py`, or VLLM_REASONING_PARSER_PLUGIN in
docker-compose.vllm.yml. vllm 0.32.0 imports the plugin in the api server before it starts any engine process
(vllm/entrypoints/launchers/launcher.py:386-387, and again at launchers/api_server/entry.py:187-188), and logs and goes
on when the file is missing or fails (vllm/utils/import_utils.py:81-98). it registers no parser.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import halo_start_patches  # noqa: E402

if not getattr(sys, "_halo_start_patches", False):
    halo_start_patches.say(f"patches {halo_start_patches.chosen()}")
    if "fa4" in halo_start_patches.chosen():
        halo_start_patches.apply_fa4()
    if {"mlp", "moe", "gemm", "layer"} & set(halo_start_patches.chosen()):
        halo_start_patches.disable_compile_cache()
    halo_start_patches.export_env()
halo_start_patches.install()
