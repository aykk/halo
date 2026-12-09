"""Prefix-tree deduplication and DFS pre-order attention masks for packed GRPO rounds: shared prefixes run once with
exact per-token depths, contiguous subtree spans for atomic-free global dK/dV, and sliding-window FA3 gather plans."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask

_FLEX_TILE = 128
_ACTIVE_TREE_MASK = threading.local()


def get_active_tree_attention_mask() -> dict[str, TreeCausalMask] | TreeCausalMask | None:
    """Return the thread-local active prefix-tree attention mask for the current backbone forward, or ``None``."""
    return getattr(_ACTIVE_TREE_MASK, "mask", None)


@contextlib.contextmanager
def active_tree_attention_mask(mask: dict[str, TreeCausalMask] | TreeCausalMask | None) -> Iterator[None]:
    """Bind ``mask`` for the duration of one backbone forward so composite wrappers need not inspect mask objects."""
    prev = getattr(_ACTIVE_TREE_MASK, "mask", None)
    _ACTIVE_TREE_MASK.mask = mask
    try:
        yield
    finally:
        _ACTIVE_TREE_MASK.mask = prev


def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def exact_tree_token_count(rows_ids: Sequence[Sequence[int]]) -> int:
    """Exact deduplicated prefix-tree token count of ``rows_ids`` in O(N log B) via sorted adjacent LCP."""
    if not rows_ids:
        return 0
    ordered = sorted(rows_ids)
    total = len(ordered[0])
    for idx in range(1, len(ordered)):
        total += len(ordered[idx]) - _lcp_len(ordered[idx - 1], ordered[idx])
    return total


def partition_prefix_tree_rows(
    rows_ids: Sequence[Sequence[int]],
    num_bins: int | None,
    budget: int,
) -> tuple[list[list[int]], list[int]]:
    """Partition ``rows_ids`` into prefix-clustered bins whose deduplicated tree token counts stay within ``budget``.

    When ``num_bins`` is ``None``, returns the minimal greedy prefix-clustered bins; otherwise splits heaviest bins at
    lowest-LCP interior boundaries (between prompt groups first) or merges lightest adjacent bins to hit ``num_bins``.
    Returns ``(bins_of_row_indices, tree_token_counts)`` sorted heaviest tree bin first.
    """
    n = len(rows_ids)
    if n == 0:
        count = max(num_bins or 0, 0)
        return [[] for _ in range(count)], [0] * count

    perm = sorted(range(n), key=lambda i: rows_ids[i])
    adj_lcp = [0] + [_lcp_len(rows_ids[perm[k - 1]], rows_ids[perm[k]]) for k in range(1, n)]

    # Greedy contiguous grouping along lexicographic order keeps shared prefixes together.
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for k, row_idx in enumerate(perm):
        row_len = len(rows_ids[row_idx])
        add = row_len if not cur else row_len - adj_lcp[k]
        if cur and cur_tokens + add > budget:
            groups.append(cur)
            cur = [row_idx]
            cur_tokens = row_len
        else:
            cur.append(row_idx)
            cur_tokens += add
    if cur:
        groups.append(cur)

    # Track perm-slice spans [lo, hi) so splits & merges compute exact tree sizes in O(span).
    spans: list[tuple[int, int]] = []
    pos = 0
    for g in groups:
        spans.append((pos, pos + len(g)))
        pos += len(g)

    def span_tokens(lo: int, hi: int) -> int:
        if lo >= hi:
            return 0
        t = len(rows_ids[perm[lo]])
        for k in range(lo + 1, hi):
            t += len(rows_ids[perm[k]]) - adj_lcp[k]
        return t

    if num_bins is not None:
        # Merge adjacent pair with smallest combined tree tokens if greedy produced more than num_bins.
        while len(spans) > num_bins:
            best_i = min(
                range(len(spans) - 1),
                key=lambda i: span_tokens(spans[i][0], spans[i + 1][1]),
            )
            spans[best_i : best_i + 2] = [(spans[best_i][0], spans[best_i + 1][1])]
        # Split heaviest splittable span at its lowest-LCP interior boundary (preferring group boundaries).
        while len(spans) < num_bins:
            splittable = [i for i, (lo, hi) in enumerate(spans) if hi - lo >= 2]
            if not splittable:
                spans.append((n, n))
                continue
            target = max(splittable, key=lambda i: span_tokens(*spans[i]))
            lo, hi = spans[target]
            # Pick interior cut k minimizing (adj_lcp[k], imbalance) so prompt groups stay intact.
            prefix_t = [0] * (hi - lo)
            prefix_t[0] = len(rows_ids[perm[lo]])
            for off in range(1, hi - lo):
                prefix_t[off] = prefix_t[off - 1] + len(rows_ids[perm[lo + off]]) - adj_lcp[lo + off]
            total_t = prefix_t[-1]
            best_k = min(
                range(lo + 1, hi),
                key=lambda k: (adj_lcp[k], abs(2 * prefix_t[k - lo - 1] - total_t)),
            )
            spans[target : target + 1] = [(lo, best_k), (best_k, hi)]

    pairs = sorted(
        [(sorted(perm[lo:hi]), span_tokens(lo, hi)) for lo, hi in spans],
        key=lambda item: -item[1],
    )
    return [p[0] for p in pairs], [p[1] for p in pairs]


class TreeCausalMask:
    """DFS pre-order prefix-tree attention metadata shared across all layers of one forward pass.

    Plain ``__slots__`` class (not a ``@dataclass``) so FSDP2's pytree input-casting traversal treats it as an opaque
    leaf and preserves the shared ``cache`` across all decoder layers and activation-checkpointing recomputes.
    """

    __slots__ = (
        "seg_tin",
        "seg_mid",
        "seg_tout",
        "seg_depth",
        "anc_ofs",
        "anc_seg",
        "pos_i32",
        "tout_per_token",
        "seq_len",
        "local_size",
        "host_tin",
        "host_mid",
        "host_tout",
        "host_depth",
        "host_anc_ofs",
        "host_anc_seg",
        "cache",
    )

    def __init__(
        self,
        seg_tin: torch.Tensor,
        seg_mid: torch.Tensor,
        seg_tout: torch.Tensor,
        seg_depth: torch.Tensor,
        anc_ofs: torch.Tensor,
        anc_seg: torch.Tensor,
        pos_i32: torch.Tensor,
        tout_per_token: torch.Tensor,
        seq_len: int,
        local_size: int | None,
        host_tin: tuple[int, ...] = (),
        host_mid: tuple[int, ...] = (),
        host_tout: tuple[int, ...] = (),
        host_depth: tuple[int, ...] = (),
        host_anc_ofs: tuple[int, ...] = (),
        host_anc_seg: tuple[int, ...] = (),
        cache: dict | None = None,
    ) -> None:
        self.seg_tin = seg_tin
        self.seg_mid = seg_mid
        self.seg_tout = seg_tout
        self.seg_depth = seg_depth
        self.anc_ofs = anc_ofs
        self.anc_seg = anc_seg
        self.pos_i32 = pos_i32
        self.tout_per_token = tout_per_token
        self.seq_len = seq_len
        self.local_size = local_size
        self.host_tin = host_tin
        self.host_mid = host_mid
        self.host_tout = host_tout
        self.host_depth = host_depth
        self.host_anc_ofs = host_anc_ofs
        self.host_anc_seg = host_anc_seg
        self.cache = {} if cache is None else cache

    def to_sliding_fa3_plan(
        self, window: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, torch.Tensor | None]:
        """Build cached ``(cu_seqlens_q, cu_seqlens_k, max_q, max_k, k_index)`` for bottom-right causal FA3 sliding
        attention without GPU syncs. ``k_index`` is ``None`` when no segment has ancestors (identity flat layout)."""
        win = self.local_size if window is None else window
        key = ("fa3_sliding_plan", win)
        if (cached := self.cache.get(key)) is not None:
            return cached
        tin = self.host_tin or tuple(self.seg_tin.tolist())
        mid = self.host_mid or tuple(self.seg_mid.tolist())
        anc_ofs = self.host_anc_ofs or tuple(self.anc_ofs.tolist())
        anc_seg = self.host_anc_seg or tuple(self.anc_seg.tolist())
        cu_q_list = [0]
        cu_k_list = [0]
        max_q = 0
        max_k = 0
        k_spans: list[tuple[int, int]] = []
        has_anc = False
        for s in range(len(tin)):
            s_tin, s_mid = tin[s], mid[s]
            q_len = s_mid - s_tin
            cu_q_list.append(cu_q_list[-1] + q_len)
            if q_len > max_q:
                max_q = q_len
            ab, ae = anc_ofs[s], anc_ofs[s + 1]
            kept: list[tuple[int, int]] = []
            if ab < ae:
                has_anc = True
                rem = None if win is None else max(win - 1, 0)
                for idx in range(ae - 1, ab - 1, -1):
                    if rem is not None and rem <= 0:
                        break
                    a = anc_seg[idx]
                    a_tin, a_mid = tin[a], mid[a]
                    a_len = a_mid - a_tin
                    take = a_len if rem is None else min(a_len, rem)
                    if take > 0:
                        kept.append((a_mid - take, a_mid))
                        if rem is not None:
                            rem -= take
                kept.reverse()
            kept.append((s_tin, s_mid))
            k_len = 0
            for lo, hi in kept:
                k_spans.append((lo, hi))
                k_len += hi - lo
            cu_k_list.append(cu_k_list[-1] + k_len)
            if k_len > max_k:
                max_k = k_len
        dev = self.seg_tin.device
        cu_q = torch.from_numpy(np.asarray(cu_q_list, dtype=np.int32)).to(dev, non_blocking=True)
        cu_k = torch.from_numpy(np.asarray(cu_k_list, dtype=np.int32)).to(dev, non_blocking=True)
        k_index: torch.Tensor | None = None
        if has_anc:
            total_k = cu_k_list[-1]
            k_np = np.empty(total_k, dtype=np.int32)
            off = 0
            for lo, hi in k_spans:
                span = hi - lo
                k_np[off : off + span] = np.arange(lo, hi, dtype=np.int32)
                off += span
            counts = np.bincount(k_np, minlength=self.seq_len)
            rev_ofs_np = np.empty(self.seq_len + 1, dtype=np.int32)
            rev_ofs_np[0] = 0
            np.cumsum(counts, dtype=np.int32, out=rev_ofs_np[1:])
            rev_idx_np = np.argsort(k_np, kind="stable").astype(np.int32, copy=False)
            k_idx_i32 = torch.from_numpy(k_np).to(dev, non_blocking=True)
            k_index = k_idx_i32.to(torch.long)
            self.cache[("fa3_sliding_csr", win)] = (
                k_idx_i32,
                torch.from_numpy(rev_ofs_np).to(dev, non_blocking=True),
                torch.from_numpy(rev_idx_np).to(dev, non_blocking=True),
            )
        plan = (cu_q, cu_k, max_q, max_k, k_index)
        self.cache[key] = plan
        return plan

    def to_sliding_csr_tensors(self, window: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return cached ``(k_idx_i32, rev_ofs, rev_idx)`` for zero-atomic CSR KV gather/reduce, or ``None`` if flat."""
        win = self.local_size if window is None else window
        if ("fa3_sliding_plan", win) not in self.cache:
            self.to_sliding_fa3_plan(win)
        return self.cache.get(("fa3_sliding_csr", win))

    def to_dense_bool_mask(self) -> torch.Tensor:
        """Exact ``[1, 1, N_tree, N_tree]`` boolean mask: ``(k <= q < tout[k]) & (pos[q] - pos[k] < window)``."""
        dev = self.pos_i32.device
        idx = torch.arange(self.seq_len, device=dev, dtype=torch.int32)
        allowed = (idx[None, :] <= idx[:, None]) & (idx[:, None] < self.tout_per_token[None, :])
        if self.local_size is not None:
            allowed &= (self.pos_i32[:, None] - self.pos_i32[None, :]) < self.local_size
        return allowed[None, None]

    def to_sliding_block_mask(self, tile: int = _FLEX_TILE) -> BlockMask:
        """Build a sparse FlexAttention ``BlockMask`` in O((N/tile)^2) without materializing a dense ``[N, N]`` mask."""
        key = ("flex_block_mask", tile, self.local_size)
        if (cached := self.cache.get(key)) is not None:
            return cached
        dev = self.pos_i32.device
        n = self.seq_len
        pad = -n % tile
        n_pad = n + pad
        # Pad sentinel: padded Q rows have pos=1e9 (never in window) and padded K cols have tout=-1 (never attended).
        pos_p = torch.nn.functional.pad(self.pos_i32, (0, pad), value=10**9) if pad else self.pos_i32
        tout_p = torch.nn.functional.pad(self.tout_per_token, (0, pad), value=-1) if pad else self.tout_per_token

        nt = n_pad // tile
        t_pos = pos_p.view(nt, tile)
        t_tout = tout_p.view(nt, tile)
        q_lo = torch.arange(0, n_pad, tile, device=dev, dtype=torch.int32)
        q_hi = torch.clamp(q_lo + tile - 1, max=max(n - 1, 0))
        k_lo = q_lo
        k_hi = k_lo + tile - 1

        tout_min = t_tout.amin(dim=1)
        tout_max = t_tout.amax(dim=1)
        pos_min = t_pos.amin(dim=1)
        pos_max = t_pos.amax(dim=1)

        # Valid query tiles (all real tokens if q_lo < n).
        q_real = q_lo < n
        k_real = k_lo < n
        reached = q_real[:, None] & k_real[None, :] & (k_lo[None, :] <= q_hi[:, None]) & (q_lo[:, None] < tout_max[None, :])
        full = q_real[:, None] & k_real[None, :] & (k_hi[None, :] <= q_lo[:, None]) & (q_hi[:, None] < tout_min[None, :])
        if pad:
            # Last real tile may contain padded tokens; mark it partial so mask_mod checks real bounds.
            last_t = (n - 1) // tile
            full[last_t, :] = False
            full[:, last_t] = False
        window = self.local_size
        if window is not None:
            reached &= (pos_min[:, None] - pos_max[None, :]) < window
            full &= (pos_max[:, None] - pos_min[None, :]) < window
        partial = reached & ~full

        def _pack(sel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            counts = sel.sum(dim=-1, dtype=torch.int32)
            indices = torch.argsort(sel.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
            return counts[None, None], indices[None, None]

        if window is not None:
            def mask_mod(b, h, q_idx, kv_idx):
                return (kv_idx <= q_idx) & (q_idx < tout_p[kv_idx]) & ((pos_p[q_idx] - pos_p[kv_idx]) < window)
        else:
            def mask_mod(b, h, q_idx, kv_idx):
                return (kv_idx <= q_idx) & (q_idx < tout_p[kv_idx])

        bm = BlockMask.from_kv_blocks(*_pack(partial), *_pack(full), BLOCK_SIZE=tile, mask_mod=mask_mod, seq_lengths=(n_pad, n_pad))
        self.cache[key] = bm
        return bm


@dataclass(frozen=True)
class PrefixTreeBuild:
    """Flattened DFS pre-order prefix-tree tensors ready for backbone forward + head log-prob gather."""

    input_ids: torch.Tensor       # [1, N_tree] int64
    position_ids: torch.Tensor    # [1, N_tree] int64
    hidden_index: torch.Tensor    # [sum(widths)] int64
    full_mask: TreeCausalMask
    sliding_mask: TreeCausalMask | None
    flat_tokens: int
    tree_tokens: int


def build_prefix_tree(
    rows_ids: Sequence[Sequence[int]],
    widths: Sequence[int],
    *,
    device: torch.device,
    sliding_window: int | None = None,
    min_savings_ratio: float = 0.05,
) -> PrefixTreeBuild | None:
    """Build a DFS pre-order compressed prefix tree over ``rows_ids`` on ``device``.

    Returns ``None`` when ``len(rows_ids) <= 1`` or shared-prefix savings are below ``min_savings_ratio``, letting
    the caller stay on flat varlen packing with zero overhead.
    """
    num_rows = len(rows_ids)
    if num_rows <= 1:
        return None
    flat_tokens = sum(len(r) for r in rows_ids)
    if flat_tokens == 0:
        return None

    # Build compressed trie via lexicographic sort + LCP stack (at most 2 * num_rows - 1 segments).
    perm = sorted(range(num_rows), key=lambda i: rows_ids[i])
    seg_tokens: list[list[int]] = []
    seg_depth: list[int] = []
    seg_parent: list[int] = []
    seg_children: list[list[int]] = []
    seg_rows: list[list[int]] = []  # original row indices ending at this segment
    roots: list[int] = []
    # Active root-to-current path: (seg_id, depth_start, depth_end)
    stack: list[tuple[int, int, int]] = []

    prev_seq: Sequence[int] = ()
    for k, row_idx in enumerate(perm):
        seq = rows_ids[row_idx]
        lcp = 0 if k == 0 else _lcp_len(prev_seq, seq)
        prev_seq = seq

        while stack and stack[-1][1] >= lcp:
            stack.pop()

        if stack and stack[-1][1] < lcp < stack[-1][2]:
            # Split top segment at depth == lcp.
            top_id, d0, d1 = stack[-1]
            cut = lcp - d0
            tail_id = len(seg_tokens)
            seg_tokens.append(seg_tokens[top_id][cut:])
            seg_depth.append(lcp)
            seg_parent.append(top_id)
            old_children = seg_children[top_id]
            seg_children.append(old_children)
            for child in old_children:
                seg_parent[child] = tail_id
            seg_tokens[top_id] = seg_tokens[top_id][:cut]
            seg_children[top_id] = [tail_id]
            stay_rows, move_rows = [], []
            for r in seg_rows[top_id]:
                (stay_rows if len(rows_ids[r]) == lcp else move_rows).append(r)
            seg_rows[top_id] = stay_rows
            seg_rows.append(move_rows)
            stack[-1] = (top_id, d0, lcp)

        parent = stack[-1][0] if stack else -1
        if lcp < len(seq):
            new_id = len(seg_tokens)
            seg_tokens.append(list(seq[lcp:]))
            seg_depth.append(lcp)
            seg_parent.append(parent)
            seg_children.append([])
            seg_rows.append([row_idx])
            if parent < 0:
                roots.append(new_id)
            else:
                seg_children[parent].append(new_id)
            stack.append((new_id, lcp, len(seq)))
        else:
            # Exact duplicate or prefix of previous row ends at parent.
            seg_rows[parent].append(row_idx)

    tree_tokens = sum(len(toks) for toks in seg_tokens)
    if min_savings_ratio > 0.0 and (flat_tokens - tree_tokens) < flat_tokens * min_savings_ratio:
        return None

    # DFS pre-order layout assigning contiguous [tin, mid) and subtree [tin, tout).
    num_segs = len(seg_tokens)
    dfs_tin: list[int] = []
    dfs_mid: list[int] = []
    dfs_tout: list[int] = []
    dfs_depth: list[int] = []
    dfs_anc_ofs: list[int] = [0]
    dfs_anc_seg: list[int] = []
    flat_ids: list[int] = []
    flat_pos: list[int] = []
    flat_tout: list[int] = []
    row_leaf_dfs = [0] * num_rows
    # Map segment dfs_id -> list of (dfs_id, depth_start, depth_end, tin) along its root-to-self path
    path_tables: list[list[tuple[int, int, int]]] = []

    cursor = 0

    def _dfs(old_id: int, anc_ids: list[int], anc_spans: list[tuple[int, int, int]]) -> None:
        nonlocal cursor
        dfs_id = len(dfs_tin)
        toks = seg_tokens[old_id]
        d0 = seg_depth[old_id]
        seg_len = len(toks)
        tin = cursor
        mid = tin + seg_len
        cursor = mid

        dfs_tin.append(tin)
        dfs_mid.append(mid)
        dfs_tout.append(0)
        dfs_depth.append(d0)
        dfs_anc_seg.extend(anc_ids)
        dfs_anc_ofs.append(len(dfs_anc_seg))

        flat_ids.extend(toks)
        flat_pos.extend(range(d0, d0 + seg_len))
        # Placeholder; filled once tout is known.
        flat_tout.extend([0] * seg_len)

        my_spans = [*anc_spans, (d0, d0 + seg_len, tin)]
        path_tables.append(my_spans)
        for r in seg_rows[old_id]:
            row_leaf_dfs[r] = dfs_id

        child_anc = [*anc_ids, dfs_id]
        for child in seg_children[old_id]:
            _dfs(child, child_anc, my_spans)

        tout = cursor
        dfs_tout[dfs_id] = tout
        for idx in range(tin, mid):
            flat_tout[idx] = tout

    for root in roots:
        _dfs(root, [], [])

    assert cursor == tree_tokens and len(dfs_tin) == num_segs

    # Map each original row's trailing [L - width - 1, L - 1) hidden positions into [0, tree_tokens).
    hidden_idx: list[int] = []
    for row_idx in range(num_rows):
        row_len = len(rows_ids[row_idx])
        w = widths[row_idx]
        p_lo, p_hi = row_len - 1 - w, row_len - 1
        emitted = 0
        for d0, d1, tin in path_tables[row_leaf_dfs[row_idx]]:
            lo = max(d0, p_lo)
            hi = min(d1, p_hi)
            if lo < hi:
                hidden_idx.extend(range(tin + (lo - d0), tin + (hi - d0)))
                emitted += hi - lo
        assert emitted == w, f"row {row_idx}: expected {w} hidden positions, got {emitted}"

    input_ids_t = torch.tensor(flat_ids, dtype=torch.long).unsqueeze(0).to(device, non_blocking=True)
    pos_i64_t = torch.tensor(flat_pos, dtype=torch.long).unsqueeze(0).to(device, non_blocking=True)
    pos_i32_t = pos_i64_t.squeeze(0).to(torch.int32)
    tout_t = torch.tensor(flat_tout, dtype=torch.int32).to(device, non_blocking=True)
    seg_tin_t = torch.tensor(dfs_tin, dtype=torch.int32).to(device, non_blocking=True)
    seg_mid_t = torch.tensor(dfs_mid, dtype=torch.int32).to(device, non_blocking=True)
    seg_tout_t = torch.tensor(dfs_tout, dtype=torch.int32).to(device, non_blocking=True)
    seg_depth_t = torch.tensor(dfs_depth, dtype=torch.int32).to(device, non_blocking=True)
    anc_ofs_t = torch.tensor(dfs_anc_ofs, dtype=torch.int32).to(device, non_blocking=True)
    anc_seg_t = torch.tensor(dfs_anc_seg, dtype=torch.int32).to(device, non_blocking=True)
    hidden_t = torch.tensor(hidden_idx, dtype=torch.long).to(device, non_blocking=True)

    host_meta = {
        "host_tin": tuple(dfs_tin),
        "host_mid": tuple(dfs_mid),
        "host_tout": tuple(dfs_tout),
        "host_depth": tuple(dfs_depth),
        "host_anc_ofs": tuple(dfs_anc_ofs),
        "host_anc_seg": tuple(dfs_anc_seg),
    }
    full_mask = TreeCausalMask(
        seg_tin=seg_tin_t,
        seg_mid=seg_mid_t,
        seg_tout=seg_tout_t,
        seg_depth=seg_depth_t,
        anc_ofs=anc_ofs_t,
        anc_seg=anc_seg_t,
        pos_i32=pos_i32_t,
        tout_per_token=tout_t,
        seq_len=tree_tokens,
        local_size=None,
        **host_meta,
    )
    sliding_mask = (
        TreeCausalMask(
            seg_tin=seg_tin_t,
            seg_mid=seg_mid_t,
            seg_tout=seg_tout_t,
            seg_depth=seg_depth_t,
            anc_ofs=anc_ofs_t,
            anc_seg=anc_seg_t,
            pos_i32=pos_i32_t,
            tout_per_token=tout_t,
            seq_len=tree_tokens,
            local_size=sliding_window,
            **host_meta,
        )
        if sliding_window is not None
        else None
    )
    return PrefixTreeBuild(
        input_ids=input_ids_t,
        position_ids=pos_i64_t,
        hidden_index=hidden_t,
        full_mask=full_mask,
        sliding_mask=sliding_mask,
        flat_tokens=flat_tokens,
        tree_tokens=tree_tokens,
    )
