"""Early scoring of a prefetched round (``HALO_EARLY_ROUND_SCORING``): while a step waits for the round it trains, the
episodes that have finished are scored on the weights the step scores the rest with, in agreed rounds of one packed bin
per rank, and the step's no-grad pass scores only the rows left."""

import dataclasses
import logging
import threading
import time
from collections.abc import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from halo.diagnostics.phase_timers import Phase
from halo.env import early_round_scoring
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.models.attention.prefix_tree import partition_prefix_tree_rows
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.environmental.step_batch import StepRows, _row_on_device
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow, single_trajectory_row
from halo.trainers.grpo.rounds.microbatch_plan import MIN_ROW_TOKENS, MicrobatchPlan, first_fit_decreasing

logger = logging.getLogger(__name__)

# The pause between two polls of a wait in which no rank held a row to score; each poll is one all-reduce.
EARLY_POLL_S = 0.05
EARLY_SCORED_ROW_FRAC_KEY = "async/early_scored_row_frac"
EARLY_SCORED_TOKEN_FRAC_KEY = "async/early_scored_token_frac"
EARLY_SCORING_ROUNDS_KEY = "async/early_scoring_rounds"


class ArrivalBoard:
    """The episodes of each prefetched round as they finish, posted from the prefetch worker's event loop and taken by
    the trainer thread. A round is keyed by its prompt list, the object the trainer holds as that round's pending entry;
    an entry holds the list, so its ``id`` names no other round while the entry lives."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rounds: dict[int, tuple[list, list[tuple[int, RolloutResult]]]] = {}

    def post(self, round_prompts: list, index: int, result: RolloutResult) -> None:
        with self._lock:
            self._rounds.setdefault(id(round_prompts), (round_prompts, []))[1].append((index, result))

    def take(self, round_prompts: list) -> list[tuple[int, RolloutResult]]:
        """The round's episodes posted since the last take, as ``(index in the round, result)``."""
        with self._lock:
            entry = self._rounds.get(id(round_prompts))
            if entry is None:
                return []
            taken = list(entry[1])
            entry[1].clear()
            return taken

    def discard(self, round_prompts: list) -> None:
        with self._lock:
            self._rounds.pop(id(round_prompts), None)

    def clear(self) -> None:
        with self._lock:
            self._rounds.clear()


@dataclasses.dataclass
class ScoredEpisode:
    """One arrived episode's rows as the step tokenizes them, each row's attended tokens as the planner counts them, and
    the ``[completion]`` log-probs of the rows scored so far (``None`` until then, and for a row no early bin takes)."""

    result: RolloutResult
    rows: list[TurnRow]
    tokens: list[int]
    logps: list[torch.Tensor | None]


def attended_tokens(row: TurnRow) -> int:
    """The row's attended tokens in the step's batch: its prompt, and its completion where a loss token keeps it."""
    return row.prompt_ids.numel() + (row.completion_ids.numel() if bool(row.loss_mask.any()) else 0)


def _row_attended_ids(row: TurnRow) -> list[int]:
    """Host token ids of ``row``'s attended span, matching :func:`attended_tokens`."""
    ids = row.prompt_ids.tolist()
    if bool(row.loss_mask.any()):
        ids.extend(row.completion_ids.tolist())
    return ids


def same_rows(early: Sequence[TurnRow], step: Sequence[TurnRow]) -> bool:
    """Whether the step's rows of an episode are the rows the wait scored: the same ids and the same attention."""
    return len(early) == len(step) and all(
        torch.equal(a.prompt_ids, b.prompt_ids)
        and torch.equal(a.completion_ids, b.completion_ids)
        and bool(a.loss_mask.any()) == bool(b.loss_mask.any())
        for a, b in zip(early, step, strict=True)
    )


class EarlyScoringMixin:
    """Mixed into the environmental trainer beside ``AsyncRolloutMixin``. The host calls :meth:`_configure_early_scoring`
    once the packed path, routing replay and the loss-forward weights are configured, takes a prefetched round through
    :meth:`_acquire_while_scoring` when armed, and its batch build calls :meth:`_match_early_scores` on the tokenized
    rows and :meth:`_plan_unscored_rows` and :meth:`_with_early_scores` around the recompute."""

    # ``_early_scoring`` (decided alike on every rank at construction) and ``_arrival_board`` are declared on
    # ``AsyncRolloutMixin``, ``_early_episodes`` (episode index -> ``ScoredEpisode``) on ``StepBatchMixin``.
    # The step's host rows in order: each row's early log-probs, or None where the step scores it.
    _early_row_scores: list[torch.Tensor | None] | None = None

    def _configure_early_scoring(self) -> None:
        """Arm where ``HALO_EARLY_ROUND_SCORING`` asks and the run passes every gate; where it does not, warn once and
        score each round after it arrives, as without the variable. Every input is rank-uniform."""
        if not early_round_scoring():
            return
        refusal = self._early_scoring_refusal()
        if refusal is not None:
            if is_global_main_process():
                logger.warning(
                    f"HALO_EARLY_ROUND_SCORING left this run scoring each round after it arrives: {refusal}"
                )
            return
        self._early_scoring = True
        self._arrival_board = ArrivalBoard()
        if is_global_main_process():
            logger.info(
                "HALO_EARLY_ROUND_SCORING: while a step waits for its prefetched round, the episodes that have finished "
                f"are scored in agreed rounds of one bin of up to {self._packed_microbatch_tokens} tokens per rank, and "
                "the step's no-grad pass scores the rest."
            )

    def _early_scoring_refusal(self) -> str | None:
        """Why this run cannot score a round early, else None."""
        if not self._prefetch_enabled:
            return "prefetch is off, so each step collects its own round and no step waits on one it could score."
        if not self._runs_logprob_recompute or self._uses_loss_forward_weights("train"):
            return (
                "the run takes no no-grad recompute of the policy's log-probs (no IS correction, beta 0 and one "
                "iteration, or loss_forward_importance_weights)."
            )
        if not self._packs_microbatches:
            return (
                "the round is scored per row; early scoring needs packed micro-batches (packed_microbatch_tokens, or "
                "HALO_PACKED_MICROBATCH_TOKENS where the run takes it)."
            )
        if self.async_config.routing_replay != "none":
            return (
                f"routing_replay: {self.async_config.routing_replay} pins each scoring call to the routing of the rows "
                "it scores, which the early bins do not carry."
            )
        if self.parallelism_config.is_tp_mode or self.parallelism_config.is_expert_tp_mode:
            return "TP and ETP followers train their leader's rollouts, which reach them only once the round is in."
        return None

    def _acquire_while_scoring(self) -> list[RolloutResult] | None:
        """COLLECTIVE on every rank of a prefetching train step: the acquire, after a wait that scores the arrivals. The
        acquire waits only for what is left of that wait's deadline."""
        self._prefetch_wait_deadline = self._score_while_waiting()
        try:
            return self._acquire_prefetched_round()
        finally:
            self._prefetch_wait_deadline = None

    def _score_while_waiting(self) -> float | None:
        """COLLECTIVE. Poll until no rank still waits for the round it trains, each poll one all-reduce of whether this
        rank waits and whether it holds a row to score. A poll at which some rank holds one runs one scoring call on
        every rank: its heaviest first-fit bin of arrived rows, or an inert row. Returns the wait's deadline (the
        acquire's own, ``episode_timeout`` past the submit timeout), ``None`` on a rank that awaits no round."""
        self._early_episodes, self._early_row_scores = {}, None
        awaited = self._prefetch_pending[0][0] if self._prefetch_inflight >= self.async_config.prefetch_depth else None
        deadline = None if awaited is None else time.monotonic() + self._prefetch_wait_timeout()
        polls = rounds = 0
        while True:
            waiting = awaited is not None and not self._awaited_round_delivered() and time.monotonic() < deadline
            # Taken once some rank is known to wait: a round already in on every rank goes to the step whole.
            if awaited is not None and (waiting or polls):
                self._admit_arrivals(awaited)
            picked = self._next_early_bin()
            anyone_waiting, anyone_ready = rank_max([int(waiting), int(bool(picked))])
            polls += 1
            if not anyone_waiting:
                break
            if anyone_ready:
                self._score_early_bin(picked)
                rounds += 1
            else:
                time.sleep(EARLY_POLL_S)
        if awaited is not None:
            self._arrival_board.discard(awaited)
        self._world_metrics.mean(EARLY_SCORING_ROUNDS_KEY, rounds)
        return deadline

    def _awaited_round_delivered(self) -> bool:
        """The worker delivers rounds in submission order, and the awaited round is the oldest pending one."""
        return not self._prefetch_queue.empty()

    def _admit_arrivals(self, awaited: list) -> None:
        """Host. Tokenize the awaited round's new arrivals as the step will."""
        for index, result in self._arrival_board.take(awaited):
            rows = self._early_episode_rows(result)
            if rows is not None:
                self._early_episodes[index] = ScoredEpisode(
                    result, rows, [attended_tokens(row) for row in rows], [None] * len(rows)
                )

    def _early_episode_rows(self, result: RolloutResult) -> list[TurnRow] | None:
        """The episode's rows, or None where tokenizing it records a batch failure or raises: the step tokenizes it again
        and records or raises in its place, so the wait leaves no trace on the fence."""
        fence = self._batch_errors
        recorded, fence.reason = fence.reason, None
        try:
            rows = (
                self._tokenize_trajectory_turns(result)
                if self.async_config.train_on_sampled_tokens
                else single_trajectory_row(self._tokenize_trajectory(result))
            )
        except Exception:  # the step's own tokenization raises it again, on every rank's fence
            rows = None
        finally:
            failed, fence.reason = fence.reason, recorded
        return None if failed is not None else rows

    def _next_early_bin(self) -> list[tuple[int, int]]:
        """``(episode, row)`` of this rank's heaviest first-fit bin of unscored rows at the packing budget. A row under
        two attended tokens (an inert row, which the scorer widens by a neighbour the batch's padding picks) or over the
        budget is left to the step."""
        budget = self._packed_microbatch_tokens
        pending = [
            (index, j)
            for index, episode in self._early_episodes.items()
            for j, (logps, tokens) in enumerate(zip(episode.logps, episode.tokens, strict=True))
            if logps is None and MIN_ROW_TOKENS <= tokens <= budget
        ]
        if not pending:
            return []
        if self._uses_prefix_tree_plan():
            rows_ids = [_row_attended_ids(self._early_episodes[index].rows[j]) for index, j in pending]
            bins, _ = partition_prefix_tree_rows(rows_ids, None, budget)
            return [pending[i] for i in sorted(bins[0])]
        lengths = [self._early_episodes[index].tokens[j] for index, j in pending]
        return [pending[i] for i in sorted(first_fit_decreasing(lengths, budget)[0])]

    def _score_early_bin(self, picked: list[tuple[int, int]]) -> None:
        """One scoring call on every rank: ``picked`` stacked as the step stacks its rows and scored by the step's own
        packed scorer, each row keeping its completion's log-probs; an inert row where this rank picked none."""
        device = self.accelerator.device
        with torch.no_grad(), self._phase_timers.span(Phase.EARLY_SCORE):
            if not picked:
                self._score_inert_row(self.model, 1, device)
                return
            rows = [self._early_episodes[index].rows[j] for index, j in picked]
            step = self._stack_rows([_row_on_device(row, device) for row in rows], device)
            logps, _, _ = self._get_per_token_logps_and_entropies(
                self.model, step.prompt_completion_ids, step.attention_mask, step.logits_to_keep, compute_entropy=False
            )
        for (index, j), row, values in zip(picked, rows, logps, strict=True):
            self._early_episodes[index].logps[j] = values[: row.completion_ids.numel()]

    def _match_early_scores(self, rollout_results: list[RolloutResult], per_trajectory: list[list[TurnRow]]) -> None:
        """Host, on the step's tokenized rows. A row the wait scored keeps its log-probs where its episode is the same
        result object at the same index and tokenized to the same rows; the step scores every other row. A content
        mismatch is warned, as tokenization is deterministic."""
        episodes, self._early_episodes = self._early_episodes, None
        if episodes is None:
            self._early_row_scores = None
            return
        scores: list[torch.Tensor | None] = []
        differing = 0
        for index, rows in enumerate(per_trajectory):
            episode = episodes.get(index)
            same = episode is not None and index < len(rollout_results) and episode.result is rollout_results[index]
            if same and same_rows(episode.rows, rows):
                scores.extend(episode.logps)
                continue
            differing += same and any(logps is not None for logps in episode.logps)
            scores.extend([None] * len(rows))
        if differing:
            logger.warning(
                f"Early scoring: {differing} arrived episode(s) tokenized to other rows at the step than in the wait; "
                "the step scored them itself."
            )
        self._early_row_scores = scores

    def _plan_unscored_rows(
        self,
        step: StepRows,
        num_dummy_rows: int,
        trained_rows: torch.Tensor | None = None,
    ) -> tuple[MicrobatchPlan, torch.Tensor, list]:
        """COLLECTIVE (the plan's agreement). The recompute's plan over the rows the wait left, this rank's mask of the
        rows it scored and their log-probs; records the share of rows and of attended tokens scored early."""
        scores, self._early_row_scores = self._early_row_scores or [], None
        rows = step.attention_mask.size(0)
        held = torch.zeros(rows, dtype=torch.bool)
        held[: len(scores)] = torch.tensor([logps is not None for logps in scores], dtype=torch.bool)
        held = held.to(step.attention_mask.device)
        if trained_rows is None:
            unscored, keep_early = ~held, held
        else:
            trained = trained_rows.to(dtype=torch.bool, device=held.device)
            unscored, keep_early = ~held & trained, held & trained
        plan = self._plan_round(
            step.attention_mask,
            num_dummy_rows,
            trained=unscored,
            input_ids=step.prompt_completion_ids,
        )
        real = rows - num_dummy_rows
        attended = step.attention_mask[:real].sum(dim=1)
        self._world_metrics.fraction(EARLY_SCORED_ROW_FRAC_KEY, held[:real].sum(), real)
        self._world_metrics.fraction(EARLY_SCORED_TOKEN_FRAC_KEY, attended[held[:real]].sum(), attended.sum())
        return plan, keep_early, scores

    @staticmethod
    def _with_early_scores(recompute_logps: torch.Tensor, held: torch.Tensor, scores: list) -> torch.Tensor:
        """The step's recompute with each early-scored row's log-probs in place. No bin held those rows, so they scored
        0, as the scorer leaves every row past its completion."""
        index = held.nonzero().flatten()
        if not index.numel():
            return recompute_logps
        padded = pad_sequence([scores[i] for i in index.tolist()], batch_first=True)
        logps = recompute_logps.to(padded.dtype)
        logps[index, : padded.size(1)] = padded
        return logps
