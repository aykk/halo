"""gemma 4 26b-a4b's decode shapes for the kernel swarm, from the config at the pinned revision.

google/gemma-4-26B-A4B-it at 4d7ae4984b7db7de8f8457170b3f1a419ee76d52, text_config: hidden_size 2816, num_experts 128,
top_k_experts 8, moe_intermediate_size 704, intermediate_size 2112 (the dense mlp beside the experts), 30 layers,
vocab_size 262144, final_logit_softcapping 30.0, hidden_activation gelu_pytorch_tanh; attention: 16 heads, head_dim 256
and 8 kv heads on the sliding layers, global_head_dim 512 and 2 kv heads on the full-attention ones (every sixth layer of
layer_types), attention_k_eq_v true.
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
HEADS, HEAD_DIM, KV_HEADS = 16, 256, 8
GLOBAL_HEAD_DIM, GLOBAL_KV_HEADS, GLOBAL_LAYERS = 512, 2, 5
# the rollout servers run at tensor-parallel 2, so a rank holds half of every expert's intermediate width
TP = 2
# an engine holds 29 to 31 of its 32 sequences through the benchmark's rounds, so decode batches sit at 30 to 32
PRIMARY_M = (30, 32)
SWEEP_M = (1, 8, 16, 24, 30, 32, 48, 64)
# h200 sxm hbm3e, the vendor's figure
H200_HBM_BYTES_PER_S = 4.8e12
# the vendors' hbm figures by the name torch.cuda.get_device_name gives, most specific first; pct_hbm is against the gpu
# a round runs on (KERNEL_HBM_BYTES_PER_S overrides), so an h100 round's shares compare with an h200 round's
HBM_BYTES_PER_S = (
    ("H200", 4.8e12),
    ("H100 NVL", 3.9e12),
    ("H100 PCIe", 2.0e12),
    ("H100", 3.35e12),
)


def hbm_bytes_per_s(device_name: str) -> float:
    return next((peak for name, peak in HBM_BYTES_PER_S if name in device_name), H200_HBM_BYTES_PER_S)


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


@dataclass(frozen=True)
class DenseShape:
    """one decode gemm on one tp rank: m tokens of width k times an [n, k] weight. count is how many of it a decode
    step runs, the weight of its time in the step."""

    name: str
    m: int
    n: int
    k: int
    count: int = 1


@dataclass(frozen=True)
class DenseMlpShape:
    """one decode call of the dense mlp on one tp rank: gate and up ([2n, k], gate first), gelu_tanh(gate) * up, down
    ([k, n]); count as in DenseShape."""

    m: int
    k: int
    n: int
    count: int = 1


def dense_shapes(m: int, tp: int = TP) -> tuple[DenseShape, ...]:
    """the step's dense gemms per rank, column-parallel ones split along n and row-parallel ones along k. read from the
    config: the global layers' value is their key (attention_k_eq_v), so their projection is taken as q and k alone;
    lm_head (one 2816 x 131072 gemm, already at about 83% of hbm in the server's profile) is left out."""
    sliding = LAYERS - GLOBAL_LAYERS
    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    global_q, global_kv = HEADS * GLOBAL_HEAD_DIM, GLOBAL_KV_HEADS * GLOBAL_HEAD_DIM
    return (
        DenseShape("qkv_sliding", m, (q + 2 * kv) // tp, HIDDEN, sliding),
        DenseShape("o_sliding", m, HIDDEN, q // tp, sliding),
        DenseShape("qk_global", m, (global_q + global_kv) // tp, HIDDEN, GLOBAL_LAYERS),
        DenseShape("o_global", m, HIDDEN, global_q // tp, GLOBAL_LAYERS),
        DenseShape("gate_up", m, 2 * DENSE_INTERMEDIATE // tp, HIDDEN, LAYERS),
        DenseShape("down", m, HIDDEN, DENSE_INTERMEDIATE // tp, LAYERS),
    )


def dense_mlp_shape(m: int, tp: int = TP) -> DenseMlpShape:
    return DenseMlpShape(m=m, k=HIDDEN, n=DENSE_INTERMEDIATE // tp, count=LAYERS)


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
# ragged n and k as the real ones (1056 = 33 x 32, 2112, 2816 = 22 x 128), m = 1 and m = 31
CPU_DENSE = (
    DenseShape("small", m=1, n=96, k=176),
    DenseShape("ragged", m=31, n=200, k=352),
    DenseShape("wide", m=8, n=264, k=128),
)
CPU_DENSE_MLP = (DenseMlpShape(m=1, k=176, n=44), DenseMlpShape(m=31, k=352, n=66))
