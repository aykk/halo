"""probe on a tiny gemma 4 text model: which check refuses packed micro-batches, and whether a packed [A, B] call
with restarting positions and no mask keeps the two documents apart. run from the halo tree's root."""
import torch

from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

torch.manual_seed(0)
model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).eval()
config = model.config
attn = effective_attn_implementation(config)
print("PROBE attn", attn, "| sliding_window", getattr(config, "sliding_window", None), "| layer_types", getattr(config, "layer_types", None))

for candidate in dict.fromkeys([attn, "sdpa", "sdpa_flex_sliding"]):
    try:
        reject_unpackable_model(model, candidate)
        print("PROBE reject_unpackable_model PASS", candidate)
    except Exception as error:
        print("PROBE reject_unpackable_model REFUSED", candidate, "|", type(error).__name__, "|", str(error))

backbone = hidden_state_backbone(model)
print("PROBE backbone", type(backbone).__name__)
vocab = config.vocab_size
la, lb = 6, 9
a = torch.randint(3, vocab, (1, la))
a_other = torch.randint(3, vocab, (1, la))
b = torch.randint(3, vocab, (1, lb))


def hidden(ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return backbone(input_ids=ids, attention_mask=None, position_ids=positions, use_cache=False).last_hidden_state[0]


restart = torch.cat([torch.arange(la), torch.arange(lb)]).unsqueeze(0)
running = torch.arange(la + lb).unsqueeze(0)
alone_a = hidden(a, torch.arange(la).unsqueeze(0))
alone_b = hidden(b, torch.arange(lb).unsqueeze(0))

for name, positions in (("restart", restart), ("no-restart", running)):
    packed = hidden(torch.cat([a, b], dim=1), positions)
    perturbed = hidden(torch.cat([a_other, b], dim=1), positions)
    print(
        f"PROBE {name}: |packed A - alone A| {(packed[:la] - alone_a).abs().max().item():.3e}"
        f" | |packed B - alone B| {(packed[la:] - alone_b).abs().max().item():.3e}"
        f" | B moved when A changed {(packed[la:] - perturbed[la:]).abs().max().item():.3e}"
    )
print("PROBE_DONE")
