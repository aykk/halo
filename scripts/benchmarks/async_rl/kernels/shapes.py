"""gemma 4 26b-a4b's decode shapes for the kernel swarm, from the config at the pinned revision.

google/gemma-4-26B-A4B-it at 4d7ae4984b7db7de8f8457170b3f1a419ee76d52, text_config: hidden_size 2816, num_experts 128,
top_k_experts 8, moe_intermediate_size 704, intermediate_size 2112 (the dense mlp beside the experts), 30 layers,
vocab_size 262144, final_logit_softcapping 30.0, hidden_activation gelu_pytorch_tanh.
"""

from dataclasses import dataclass

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
HIDDEN = 2816
EXPERTS = 128
TOP_K = 8
MOE_INTERMEDIATE = 704
DENSE_INTERMEDIATE = 2112
LAYERS = 30
VOCAB = 262144
FINAL_LOGIT_SOFTCAP = 30.0
# the rollout servers run at tensor-parallel 2, so a rank holds half of every expert's intermediate width
TP = 2
# an engine holds 29 to 31 of its 32 sequences through the benchmark's rounds, so decode batches sit at 30 to 32
PRIMARY_M = (30, 32)
SWEEP_M = (1, 8, 16, 24, 30, 32, 48, 64)
# h200 sxm hbm3e, the vendor's figure
H200_HBM_BYTES_PER_S = 4.8e12


@dataclass(frozen=True)
class MoeShape:
    """one decode call of the expert block on one tp rank: m tokens of width k, n the rank's intermediate width."""

    m: int
    k: int
    n: int
    experts: int
    top_k: int


@dataclass(frozen=True)
class VocabShape:
    """one decode step's logits: m rows of vocab entries."""

    m: int
    vocab: int


def moe_shape(m: int, tp: int = TP) -> MoeShape:
    return MoeShape(m=m, k=HIDDEN, n=MOE_INTERMEDIATE // tp, experts=EXPERTS, top_k=TOP_K)


def vocab_shape(m: int) -> VocabShape:
    return VocabShape(m=m, vocab=VOCAB)


# decode batches a candidate must handle; larger batches (prefill) stay on stock in the server
MAX_M = 64
# request slots the sampler's per-request tables hold; rows reach them through idx_mapping
REQUEST_SLOTS = 64
MAX_CONFIGS = 6
MAX_ROUND_CONFIGS = 72

# small enough for triton's cpu interpreter, with the real structure: top-8 of more experts than 8, dimensions that are
# not powers of two (the real n = 352 = 11 x 32 and k = 2816 = 22 x 128 leave ragged tiles), m = 1 and m = 31, and the
# full 128 experts once so the last expert id is reached
CPU_MOE = (
    MoeShape(m=1, k=176, n=44, experts=16, top_k=8),
    MoeShape(m=31, k=352, n=88, experts=128, top_k=8),
    MoeShape(m=8, k=256, n=64, experts=16, top_k=8),
)
CPU_VOCAB = (VocabShape(m=8, vocab=3000), VocabShape(m=17, vocab=8195))
