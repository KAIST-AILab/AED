"""UED teacher — Robust PLR (PLR⊥) with adaptive replay selection.

Level scoring follows PLR (Jiang et al., 2021): each level's score is the
configured latest learnability estimate (episode-only, or the historical max
of episode and dense-component signals), with no EWMA smoothing (raw
replacement, α=1.0 — the PLR default).

The legacy stationary hierarchical UCB selector (``ucb_variant=stationary``)
uses cached level scores and lifetime pull counts:
  s(φ) ← configured latest learnability(φ)
  s(c) = mean_{φ ∈ B_c} s(φ)
  c_t  = argmax_c [ s(c) + β_c √(log t / (n_c + 1)) ]
  φ_t  = argmax_φ [ s(φ) + β_φ √(log N_c / (n_φ + 1)) ]

The non-stationary selector (``ucb_variant=discounted``) instead maintains
lazily discounted sufficient statistics in trainer-round/policy-version time.
Its replay path is category D-UCB -> environment D-UCB, while new application
generation follows an exogenous target prior.  Exact environment duplication
inside a batch is forbidden; category repetition is a soft D-UCB decision, not
a quota.  Score update is raw replacement and gradient is taken only on
replayed levels (PLR⊥).
"""
from __future__ import annotations

import json
import math
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import category_slug, list_categories, resolve_category_slug
from .difficulty import repair_difficulty_dict


# ── Difficulty space ─────────────────────────────────────────────────

@dataclass
class DifficultySpec:
    name: str
    lo: int
    hi: int


DIFFICULTY_SPACE: list[DifficultySpec] = [
    DifficultySpec("avg_elements_per_page", 3, 10),
    DifficultySpec("task_count",            2,  8),
    DifficultySpec("max_task_path",         3, 20),
]
DIFFICULTY_NAMES = [d.name for d in DIFFICULTY_SPACE]
DIFFICULTY_BY_NAME = {d.name: d for d in DIFFICULTY_SPACE}

def _repair_difficulty(difficulty: dict[str, Any]) -> dict[str, Any]:
    return repair_difficulty_dict(difficulty)


def random_difficulty(rng: random.Random | None = None) -> dict[str, Any]:
    rng = rng or random
    difficulty: dict[str, Any] = {
        d.name: rng.randint(d.lo, d.hi) for d in DIFFICULTY_SPACE
    }
    return _repair_difficulty(difficulty)


def edit_difficulty(
    parent_difficulty: dict[str, Any],
    n_entries: int = 2,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    rng = rng or random
    child = dict(parent_difficulty)
    chosen = rng.sample(
        DIFFICULTY_NAMES, k=min(n_entries, len(DIFFICULTY_NAMES))
    )
    for name in chosen:
        spec = DIFFICULTY_BY_NAME[name]
        delta = rng.choice([-1, 1])
        child[name] = max(spec.lo, min(spec.hi, child[name] + delta))
    return _repair_difficulty(child)


# ── Level record ─────────────────────────────────────────────────────

def frontier(r: float) -> float:
    """Frontier weight: peaks at r=0.5, zero at r=0 and r=1.
    Targets environments that are solvable but challenging."""
    r = max(0.0, min(1.0, float(r)))
    return 4.0 * r * (1.0 - r)


@dataclass
class LevelRecord:
    level_id: str
    category: str
    difficulty: dict[str, Any]
    ui_path: str | None = None
    score: float = 0.0
    learnability: float = 0.0
    reward_latest: float = 0.0
    staleness: int = 0
    last_seen: int = 0
    # Trainer-round/policy version at which this score was measured.  Keep this
    # separate from ``last_seen``/proposal staleness: a batched round proposes
    # several levels under one policy, so proposal-slot time is not score age.
    last_scored_round: int = 0
    n_visits: int = 0
    # Lazily decayed sufficient statistics for the non-stationary UCB arm.
    # Keeping these separate from lifetime ``n_visits`` preserves the existing
    # PLR/stationary-UCB contracts and makes discounted save/resume exact.
    ducb_count: float = 0.0
    ducb_reward_sum: float = 0.0
    ducb_last_round: int = 0
    total_reward: float = 0.0
    num_episodes: int = 0
    max_reward: float = 0.0
    quality_score: float = 0.0
    component_learnability: float = 0.0
    component_latest: dict[str, float] = field(default_factory=dict)
    parent_id: str | None = None
    mutation_type: str | None = None
    chain_depth: int = 0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / max(self.num_episodes, 1)


# ── UED Teacher ──────────────────────────────────────────────────────

@dataclass
class UEDConfig:
    # Top-level curriculum switch. ``adaptive`` preserves PLR/UCB/ACCEL.
    # ``simple_path`` is a non-adaptive control: semantic categories are
    # allocated by an exact uniform deficit scheduler and environments within
    # each category are visited least-first.  Task-path staging is applied by
    # UEDBridge, where the exact task transition lengths are available.
    curriculum_mode: str = "adaptive"  # adaptive | simple_path
    simple_path_start: int = 4
    simple_path_end: int = 20
    simple_path_stage_steps: int = 10
    simple_path_increment: int = 2
    # Width of the active path-length band ending at the current ceiling.
    # Zero means a cumulative prefix (all tasks no longer than the ceiling).
    simple_path_window: int = 4
    # Reproducible curriculum sampling. Keep this RNG separate from rollout/model
    # RNGs so unrelated library calls cannot perturb the selected level stream.
    seed: int = 0
    # PLR
    plr_strategy: str = "rank"           # "rank" or "score"
    replay_prob: float = 0.7
    adaptive_replay: bool = True
    # ``capacity`` is the historical schedule. ``frontier`` spends more of the
    # finite rollout budget replaying levels while the scored buffer contains
    # solvable-but-challenging tasks, and returns to new-level discovery when
    # the buffer is mostly impossible or mastered. ``gradient_support`` is the
    # GRPO-specific controller: it measures the fraction of scored levels whose
    # selected level-score signal has non-zero positive advantage.
    adaptive_replay_strategy: str = "capacity"  # capacity | frontier | gradient_support
    replay_prob_min: float = 0.5
    replay_prob_max: float = 0.8
    # Category sampling — PLR additive mixture (Jiang et al. 2021, arXiv:2010.03934):
    #   P(c) = (1-ρ_cat)·d_score(c) + ρ_cat·d_staleness(c);  d_score ∝ s(c)^{1/α} (or 1/rank)
    #   (exponent is 1/α, so SMALLER α = sharper; ρ_cat is the coverage dial.)
    category_temperature: float = 1.0   # α
    category_staleness_coef: float = 0.3  # ρ_cat: coverage dial (0.1→0.3, DCD canonical) — higher = more uniform category coverage, guarantees revisiting neglected categories
    category_uniform_if_flat: bool = True
    flat_score_eps: float = 1e-6
    # Minimum task-averaged positive advantage that counts as useful GRPO
    # support for the replay/discovery controller.  Keep this separate from
    # ``flat_score_eps``: the latter is only a numerical tie tolerance, while
    # values below 1e-2 are too small to justify spending more rollout budget
    # on replay in the short deadline run.
    gradient_support_eps: float = 1e-2
    # Source used for PLR/UCB level scores and ``gradient_support`` adaptive
    # replay. ``max`` preserves the historical behaviour: either sparse episode
    # return variance or dense navigation-component variance can support a
    # level. ``episode`` is the exact-outcome mode: dense components remain
    # observable in telemetry but cannot raise the level score/replay budget.
    level_score_mode: str = "max"  # max | episode
    # Instance sampling — same PLR additive mixture:
    #   P(φ|c) = (1-ρ_inst)·d_score(φ) + ρ_inst·d_staleness(φ);  d_score ∝ s(φ)^{1/β}
    instance_temperature: float = 0.5   # β
    instance_staleness_coef: float = 0.1  # ρ_inst
    instance_uniform_if_flat: bool = True

    # Hierarchical UCB selection — replaces staleness mixture when enabled.
    #   s(c) = mean_{φ ∈ B_c} s(φ)                              (buffer aggregation)
    #   c_t  = argmax_c [ s(c) + β_c √(log(t+1)/(n_c+1)) ]     (category UCB)
    #   φ_t  = argmax_φ [ s(φ) + β_φ √(log(N_c+1)/(n_φ+1)) ]  (instance UCB)
    use_ucb: bool = False
    ucb_variant: str = "stationary"  # stationary | discounted
    replay_selector: str = "discounted_ucb"
    ucb_beta_category: float = 1.0      # β_c: category exploration coefficient
    ucb_beta_instance: float = 1.0      # β_φ: instance exploration coefficient
    ucb_discount_category: float = 0.97
    ucb_discount_instance: float = 0.97
    ucb_epsilon: float = 1e-8
    # Candidate category supply remains exogenous while D-UCB allocates replay.
    separate_generation_prior: bool = False
    # curriculum score mode:
    #  - positive_advantage: legacy regret signal from normalized trajectory
    #    advantages (mean over task-group means).
    #  - binary_frontier: legacy exact terminal bits -> 4*p*(1-p).
    #  - group_informativeness: exact terminal bits -> normalized probability
    #    that a fixed-size GRPO group contains both successes and failures,
    #    [1-p^G-(1-p)^G]/[1-2^(1-G)].
    #  - dense_competence_frontier: verified completion plus capped,
    #    route-neutral graph progress -> 4*mu*(1-mu).
    #  - frontier_variance: reward-variance frontier signal
    #    4*Var(r)/(R^2), R = reward_max - reward_min, on per-task episode rewards.
    curriculum_score_mode: str = "positive_advantage"  # positive_advantage | binary_frontier | group_informativeness | dense_competence_frontier | frontier_variance
    dense_competence_partial_cap: float = 0.5
    frontier_variance_reward_min: float = 0.0
    frontier_variance_reward_max: float = 1.0
    # ``adaptive`` preserves the original category UCB/PLR teacher.
    # ``target_prior`` treats semantic category as exogenous task context and
    # uses UCB only for env selection within that context.
    category_sampling: str = "adaptive"  # adaptive | target_prior
    category_target_prior: dict[str, float] | None = None
    # ``hierarchical`` first selects a semantic category and then an env within
    # that category. ``flat`` treats every materialized application as one PLR
    # level: replay is global, while new-level generation alone follows the
    # fixed semantic target prior.  Category remains metadata/evaluation
    # context; it is not an adaptive replay arm in flat mode.
    sampling_scope: str = "hierarchical"  # hierarchical | flat

    # Buffer
    buffer_capacity: int = 500
    warmup_levels: int = 16

    # ACCEL
    edit_prob: float = 0.5
    edit_top_k: int = 16
    edit_n_entries: int = 2
    mutation_weights: dict[str, float] = field(default_factory=lambda: {
        "perturb_difficulty":         0.08,
        "shuffle_elements":           0.10,
        "add_popup":                  0.10,
        "add_tasks":                  0.12,
        "add_home_page":              0.08,
        "add_app_drawer":             0.08,
        "compose_multi_app_launcher": 0.12,
        "insert_intermediate_page":   0.14,
        "swap_labels":                0.08,
        "reskin":                     0.08,
        "reorder_nav":                0.08,
        "parametric_resample":        0.06,
    })
    max_mutation_chain: int = 4


class UEDTeacher:
    """PLR + ACCEL teacher with hierarchical category/instance scoring."""

    def __init__(self, catalog: dict[str, Any], config: UEDConfig | None = None):
        self.config = config or UEDConfig()
        if self.config.curriculum_mode not in {"adaptive", "simple_path"}:
            raise ValueError(
                "curriculum_mode must be 'adaptive' or 'simple_path', "
                f"got {self.config.curriculum_mode!r}"
            )
        if self.config.simple_path_start <= 0:
            raise ValueError("simple_path_start must be positive")
        if self.config.simple_path_end < self.config.simple_path_start:
            raise ValueError(
                "simple_path_end must be >= simple_path_start"
            )
        if self.config.simple_path_stage_steps <= 0:
            raise ValueError("simple_path_stage_steps must be positive")
        if self.config.simple_path_increment <= 0:
            raise ValueError("simple_path_increment must be positive")
        if self.config.simple_path_window < 0:
            raise ValueError("simple_path_window must be >= 0")
        if self.config.curriculum_mode == "simple_path":
            if self.config.use_ucb:
                raise ValueError("simple_path curriculum requires use_ucb=False")
            if self.config.edit_prob > 0.0:
                raise ValueError("simple_path curriculum requires edit_prob=0")
            if self.config.sampling_scope != "hierarchical":
                raise ValueError(
                    "simple_path curriculum requires hierarchical sampling_scope"
                )
            if self.config.category_sampling != "target_prior":
                raise ValueError(
                    "simple_path curriculum requires category_sampling='target_prior'"
                )
            prior = self.config.category_target_prior
            if prior:
                masses = [float(value) for value in prior.values()]
                if masses and not all(
                    math.isclose(value, masses[0], rel_tol=0.0, abs_tol=1e-12)
                    for value in masses
                ):
                    raise ValueError(
                        "simple_path curriculum requires a uniform category prior"
                    )
        if self.config.adaptive_replay_strategy not in {
            "capacity",
            "frontier",
            "gradient_support",
        }:
            raise ValueError(
                "adaptive_replay_strategy must be 'capacity', 'frontier', or "
                "'gradient_support', "
                f"got {self.config.adaptive_replay_strategy!r}"
            )
        if not (
            0.0 <= self.config.replay_prob_min
            <= self.config.replay_prob_max <= 1.0
        ):
            raise ValueError(
                "replay probability bounds must satisfy "
                "0 <= replay_prob_min <= replay_prob_max <= 1"
            )
        if self.config.gradient_support_eps < 0.0:
            raise ValueError("gradient_support_eps must be non-negative")
        if self.config.category_sampling not in {"adaptive", "target_prior"}:
            raise ValueError(
                "category_sampling must be 'adaptive' or 'target_prior', "
                f"got {self.config.category_sampling!r}"
            )
        if self.config.sampling_scope not in {"hierarchical", "flat"}:
            raise ValueError(
                "sampling_scope must be 'hierarchical' or 'flat', "
                f"got {self.config.sampling_scope!r}"
            )
        if self.config.ucb_variant not in {"stationary", "discounted"}:
            raise ValueError(
                "ucb_variant must be 'stationary' or 'discounted', "
                f"got {self.config.ucb_variant!r}"
            )
        if self.config.ucb_variant == "discounted" and not self.config.use_ucb:
            raise ValueError("discounted UCB requires use_ucb=True")
        if (
            self.config.ucb_variant == "discounted"
            and self.config.sampling_scope != "hierarchical"
        ):
            raise ValueError(
                "discounted UCB requires hierarchical sampling_scope"
            )
        if (
            self.config.ucb_variant == "discounted"
            and not self.config.separate_generation_prior
        ):
            raise ValueError(
                "discounted UCB requires separate_generation_prior=True so "
                "candidate supply is not coupled to replay utility"
            )
        if (
            self.config.ucb_variant == "discounted"
            and self.config.category_sampling != "target_prior"
        ):
            raise ValueError(
                "discounted UCB requires category_sampling='target_prior'; "
                "D-UCB controls replay while generation follows that fixed prior"
            )
        if (
            self.config.ucb_variant == "discounted"
            and self.config.curriculum_score_mode
            not in {
                "binary_frontier",
                "group_informativeness",
                "dense_competence_frontier",
                "frontier_variance",
            }
        ):
            raise ValueError(
                "discounted UCB requires a bounded curriculum score mode: "
                "'binary_frontier', 'group_informativeness', "
                "'dense_competence_frontier', or 'frontier_variance'"
            )
        if (
            self.config.ucb_variant == "discounted"
            and self.config.level_score_mode != "episode"
        ):
            raise ValueError(
                "discounted UCB requires level_score_mode='episode'; dense "
                "component dispersion is telemetry and cannot alter its reward"
            )
        if (
            self.config.ucb_variant == "discounted"
            and (
                self.config.category_staleness_coef != 0.0
                or self.config.instance_staleness_coef != 0.0
            )
        ):
            raise ValueError(
                "discounted UCB must not be stacked with PLR staleness; set "
                "both category_staleness_coef and instance_staleness_coef to 0"
            )
        for name, value in (
            ("ucb_discount_category", self.config.ucb_discount_category),
            ("ucb_discount_instance", self.config.ucb_discount_instance),
        ):
            if not (0.0 < value < 1.0):
                raise ValueError(f"{name} must satisfy 0 < gamma < 1")
        if (
            self.config.ucb_beta_category < 0.0
            or self.config.ucb_beta_instance < 0.0
        ):
            raise ValueError("UCB exploration coefficients must be non-negative")
        if self.config.replay_selector not in {
            "discounted_ucb", "stationary_ucb", "uniform", "staleness",
        }:
            raise ValueError("Unknown hierarchical replay selector")
        if self.config.replay_selector != "discounted_ucb" and (
            not self.config.use_ucb or self.config.ucb_variant != "discounted"
        ):
            raise ValueError("Matched replay controls require replay-first scheduling")
        if self.config.ucb_epsilon <= 0.0:
            raise ValueError("ucb_epsilon must be positive")
        if self.config.curriculum_score_mode not in {
            "positive_advantage",
            "binary_frontier",
            "group_informativeness",
            "dense_competence_frontier",
            "frontier_variance",
        }:
            raise ValueError(
                "curriculum_score_mode must be 'positive_advantage' or "
                "'binary_frontier'/'group_informativeness'/"
                "'dense_competence_frontier'/"
                f"'frontier_variance', got {self.config.curriculum_score_mode!r}"
            )
        if not (0.0 < self.config.dense_competence_partial_cap < 1.0):
            raise ValueError(
                "dense_competence_partial_cap must satisfy 0 < kappa < 1"
            )
        if self.config.curriculum_score_mode == "frontier_variance":
            if not math.isfinite(self.config.frontier_variance_reward_min) or not math.isfinite(
                self.config.frontier_variance_reward_max
            ):
                raise ValueError(
                    "frontier_variance reward bounds must be finite"
                )
            if self.config.frontier_variance_reward_max <= self.config.frontier_variance_reward_min:
                raise ValueError(
                    "frontier_variance_reward_max must be greater than frontier_variance_reward_min"
                )
        if self.config.sampling_scope == "flat" and self.config.use_ucb:
            raise ValueError(
                "flat sampling_scope requires use_ucb=False; global replay "
                "uses rank/staleness PLR rather than stationary UCB counts"
            )
        if self.config.sampling_scope == "flat" and self.config.edit_prob > 0.0:
            raise ValueError(
                "flat sampling_scope pilot requires edit_prob=0; enable ACCEL "
                "only in a separate causal arm"
            )
        if self.config.edit_top_k <= 0:
            raise ValueError("edit_top_k must be positive")
        if self.config.max_mutation_chain < 0:
            raise ValueError("max_mutation_chain must be non-negative")
        if self.config.level_score_mode not in {"max", "episode"}:
            raise ValueError(
                "level_score_mode must be 'max' or 'episode', "
                f"got {self.config.level_score_mode!r}"
            )
        self._rng = random.Random(self.config.seed)
        self.catalog = catalog
        self._apps = catalog.get("apps", [])
        self._category_label: dict[str, str] = {}
        for app in self._apps:
            slug = category_slug(app)
            self._category_label[slug] = app.get("category_name", slug)
        self.categories: list[str] = list_categories(catalog)

        self.buffer: dict[str, LevelRecord] = {}
        self.category_staleness: dict[str, int] = {c: 0 for c in self.categories}
        self.category_select_counts: dict[str, int] = {c: 0 for c in self.categories}
        # Separate from replay exposure: flat PLR may intentionally replay one
        # category more often, but that feedback must not skew the fixed prior
        # used to introduce genuinely new application levels.
        self.category_generation_counts: dict[str, int] = {
            c: 0 for c in self.categories
        }
        # Category D-UCB receives direct semi-bandit feedback from the selected
        # replay environment.  It deliberately does not aggregate cached child
        # scores, which may have been measured by different policy versions.
        self.category_ducb_count: dict[str, float] = {
            c: 0.0 for c in self.categories
        }
        self.category_ducb_reward_sum: dict[str, float] = {
            c: 0.0 for c in self.categories
        }
        self.category_ducb_last_round: dict[str, int] = {
            c: 0 for c in self.categories
        }
        # New-generation target-prior accounting is transactional. A category
        # is reserved at proposal time and charged only after the generated env
        # materializes with at least one usable task row.
        self._pending_generation_reservations: dict[str, str] = {}
        self.iter_count = 0
        self.round_count = 0
        self._level_counter = 0
        # Levels selected for score-only evaluation in the current trainer
        # round.  They are temporarily excluded from subsequent proposals so a
        # multi-level batch cannot select the same never-scored level twice.
        self._pending_score_ids: set[str] = set()
        # Replay proposals need the same within-round reservation.  Without it,
        # deterministic UCB can select the exact same level for every level
        # slot before any rollout report increments n_visits, duplicating all
        # task groups and wasting the curriculum batch.
        self._pending_replay_ids: set[str] = set()
        # Batched UCB receives no score feedback between level slots.  Reserve a
        # selected category until the next trainer-round boundary so deterministic
        # argmax cannot fill all slots with the same category.  Long-horizon UCB
        # priorities are unchanged; only within-round duplication is prevented.
        self._pending_categories: set[str] = set()
        # Discounted UCB uses soft multiple-play diversity instead of the hard
        # category exclusion above.  A pending pull affects only the confidence
        # denominator until its rollout returns.  Exact env duplicates remain
        # forbidden by ``_pending_replay_ids``.
        self._pending_category_pull_counts: dict[str, int] = {}
        self._pending_category_feedback: dict[str, str] = {}
        self._selected_batch_categories: list[str] = []
        self._last_category_ducb: dict[str, dict[str, float]] = {}
        self._last_instance_ducb: dict[str, dict[str, float]] = {}
        # Ages of every replay score selected in the current trainer round.
        # This is the actual selection distribution used by the curriculum,
        # unlike a whole-buffer age histogram.
        self._selected_replay_score_ages: list[int] = []
        # Optional deterministic eligibility gate installed by UEDBridge after
        # validating the preloaded simple curriculum. Adaptive mode leaves it
        # unset and therefore sees the complete buffer.
        self._simple_eligible_level_ids: set[str] | None = None
        self._lock = threading.RLock()

        # (legacy — kept for save/load backward compat, not used in UCB selection)
        self.category_learnability_ewma: dict[str, float] = {c: 0.0 for c in self.categories}

    @property
    def rng(self) -> random.Random:
        """Curriculum-local RNG shared by deterministic bridge sampling."""
        return self._rng

    def clear_pending_scores(self) -> None:
        """Release proposal reservations left by the previous trainer round.

        Successful reports remove their own level reservation.  Clearing at the
        next proposal boundary also makes a level retryable after an interrupted
        or non-finite rollout and releases the previous round's category batch.
        """
        with self._lock:
            # One call is one trainer-round proposal boundary in both the verl
            # bridge and the standalone curriculum loop.
            self.round_count += 1
            self._pending_score_ids.clear()
            self._pending_replay_ids.clear()
            self._pending_categories.clear()
            self._pending_category_pull_counts.clear()
            self._pending_category_feedback.clear()
            self._selected_batch_categories.clear()
            # Any reservation surviving to the next round did not produce a
            # usable generated level and must not consume the target prior.
            self._pending_generation_reservations.clear()
            self._selected_replay_score_ages.clear()

    def mark_pending_score(self, env_id: str) -> None:
        """Reserve a newly materialized level until its score-only report."""
        with self._lock:
            if env_id in self.buffer:
                self._pending_score_ids.add(env_id)

    def commit_generated_env(self, env_id: str) -> bool:
        """Charge a target-prior reservation after usable materialization."""
        with self._lock:
            category = self._pending_generation_reservations.pop(env_id, None)
            if category is None:
                return False
            self.category_generation_counts[category] = (
                self.category_generation_counts.get(category, 0) + 1
            )
            return True

    def cancel_generated_env(self, env_id: str) -> bool:
        """Release a failed/invalid target-prior reservation without charge."""
        with self._lock:
            return self._pending_generation_reservations.pop(env_id, None) is not None

    def discard_unscored_env(self, env_id: str) -> bool:
        """Remove an invalid materialization before it enters PLR admission.

        Generated candidates are allowed to exceed the nominal buffer capacity
        transiently so they can receive their mandatory score-only rollout.
        A candidate that produced no usable task rows must therefore be removed
        explicitly instead of occupying an unevaluated overflow slot.
        """
        with self._lock:
            record = self.buffer.get(env_id)
            if (
                record is None
                or record.n_visits != 0
                or env_id in self._pending_replay_ids
            ):
                return False
            self._pending_score_ids.discard(env_id)
            self._pending_generation_reservations.pop(env_id, None)
            del self.buffer[env_id]
            return True

    def _evict_to_capacity(self) -> None:
        """Prune scored levels only after candidate score-only admission.

        Comparing a brand-new level's default score of zero with incumbents
        before its rollout permanently freezes discovery once all incumbents
        are positive.  We instead permit at most a small in-round overflow and
        prune after feedback, while protecting still-pending score/replay rows.
        """
        while len(self.buffer) > self.config.buffer_capacity:
            candidates = [
                record
                for record in self.buffer.values()
                if (
                    record.n_visits > 0
                    and record.level_id not in self._pending_score_ids
                    and record.level_id not in self._pending_replay_ids
                )
            ]
            if not candidates:
                return
            worst = min(
                candidates,
                key=lambda record: (
                    record.score,
                    record.last_scored_round,
                    record.level_id,
                ),
            )
            self._pending_category_feedback.pop(worst.level_id, None)
            del self.buffer[worst.level_id]

    def _instances(
        self,
        category: str | None = None,
        *,
        scored: bool | None = None,
    ) -> list[LevelRecord]:
        """Return materialized levels, optionally filtered by score history."""
        rows = [
            r
            for r in self.buffer.values()
            if r.ui_path is not None and (category is None or r.category == category)
        ]
        if scored is True:
            rows = [r for r in rows if r.n_visits > 0]
        elif scored is False:
            rows = [
                r
                for r in rows
                if r.n_visits == 0 and r.level_id not in self._pending_score_ids
            ]
        return rows

    def _propose_unscored_existing(
        self, category: str | None = None
    ) -> dict[str, Any] | None:
        """Select an existing never-scored level as ``new`` (score-only).

        Preloaded SFT levels are materialized but have no PLR score.  They must
        pass through the same score-only path as generated levels before they
        become replay-eligible.  During the initial warmup, choose among the
        least-visited categories to guarantee broad seed coverage.
        """
        candidates = self._instances(category, scored=False)
        if not candidates:
            return None
        if category is None:
            counts = {
                c: self.category_select_counts.get(c, 0)
                for c in {r.category for r in candidates}
            }
            min_count = min(counts.values())
            candidate_categories = sorted(
                c for c, count in counts.items() if count == min_count
            )
            selected_category = self._rng.choice(candidate_categories)
            candidates = [r for r in candidates if r.category == selected_category]
        instance = self._rng.choice(candidates)
        self._pending_score_ids.add(instance.level_id)
        self._update_staleness(instance.category, instance.level_id)
        return {
            "mode": "new",
            "category": instance.category,
            "category_name": self._category_label.get(
                instance.category, instance.category
            ),
            "difficulty": dict(instance.difficulty),
            "env_id": instance.level_id,
            "ui_structure_path": instance.ui_path,
            "preloaded_score_only": True,
        }

    # ── Category score aggregation ─────────────────────────────────

    def _category_score(self, category: str) -> float:
        """Average instance score for a category: s(c) = mean(s(φ)) for φ ∈ B_c"""
        # Never-scored materialized levels are new candidates, not replay
        # evidence.  Excluding them prevents their default zero from diluting a
        # category's learned curriculum score.
        instances = self._instances(category, scored=True)
        instances = [
            r for r in instances if r.level_id not in self._pending_replay_ids
        ]
        if not instances:
            return 0.0
        return sum(r.score for r in instances) / len(instances)

    def _select_category(self) -> str:
        """PLR-style: P(c) = (1-ρ) · d_score(c) + ρ · d_staleness(c)"""
        if not self.categories:
            return "default"

        alpha = max(1e-6, self.config.category_temperature)
        rho = self.config.category_staleness_coef

        scores = [(c, self._category_score(c)) for c in self.categories]
        score_values = [s for _, s in scores]
        flat_scores = (
            max(score_values) - min(score_values) <= self.config.flat_score_eps
            if score_values else True
        )

        if self.config.category_uniform_if_flat and flat_scores:
            d_score = {c: 1.0 / len(self.categories) for c in self.categories}
        elif self.config.plr_strategy == "score":
            # Score-proportional: P(c) ∝ s(c)^{1/α}
            d_score = {c: max(s, 1e-8) ** (1.0 / alpha) for c, s in scores}
        else:
            # Rank-based: P(c) ∝ (1/rank(c))^{1/α}
            sorted_by_score = sorted(scores, key=lambda x: x[1], reverse=True)
            score_rank = {c: rank + 1 for rank, (c, _) in enumerate(sorted_by_score)}
            d_score = {c: (1.0 / score_rank[c]) ** (1.0 / alpha) for c in self.categories}

        total_s = sum(d_score.values())
        if total_s > 0:
            d_score = {c: v / total_s for c, v in d_score.items()}

        # d_staleness: proportional to category staleness
        stales = {c: self.category_staleness.get(c, 0) for c in self.categories}
        total_st = sum(stales.values())
        if total_st > 0:
            d_stale = {c: stales[c] / total_st for c in self.categories}
        else:
            d_stale = {c: 1.0 / len(self.categories) for c in self.categories}

        # Additive mixture: P(c) = (1-ρ) * d_score(c) + ρ * d_staleness(c)
        weights = [(1.0 - rho) * d_score[c] + rho * d_stale[c]
                   for c in self.categories]

        total = sum(weights)
        if total <= 0:
            return self._rng.choice(self.categories)

        return self._rng.choices(self.categories, weights=weights, k=1)[0]

    def _select_instance(
        self, category: str | None = None
    ) -> LevelRecord | None:
        """Rank/staleness PLR over one category or the global env buffer.

        ``category=None`` is the flat application-level curriculum.  The score
        and staleness distributions are normalized over every scored env,
        removing category-first gating without changing PLR-perp admission.
        """
        # Strict PLR-perp: only levels with a prior score-only report may replay.
        instances = self._instances(category, scored=True)
        instances = [
            r for r in instances if r.level_id not in self._pending_replay_ids
        ]
        if not instances:
            return None
        if len(instances) == 1:
            return instances[0]

        beta = max(1e-6, self.config.instance_temperature)
        rho = self.config.instance_staleness_coef

        if self.config.plr_strategy == "score":
            vals = [r.score for r in instances]
            flat_scores = max(vals) - min(vals) <= self.config.flat_score_eps
        else:
            vals = [r.score for r in instances]
            flat_scores = max(vals) - min(vals) <= self.config.flat_score_eps

        if self.config.instance_uniform_if_flat and flat_scores:
            d_score = {r.level_id: 1.0 / len(instances) for r in instances}
        elif self.config.plr_strategy == "score":
            # Score-proportional: P(φ) ∝ s(φ)^{1/β}
            d_score = {r.level_id: max(r.score, 1e-8) ** (1.0 / beta)
                       for r in instances}
        else:
            # Rank-based: P(φ) ∝ (1/rank(φ))^{1/β}
            sorted_by_score = sorted(instances, key=lambda r: r.score, reverse=True)
            score_rank = {r.level_id: rank + 1 for rank, r in enumerate(sorted_by_score)}
            d_score = {r.level_id: (1.0 / score_rank[r.level_id]) ** (1.0 / beta)
                       for r in instances}

        total_s = sum(d_score.values())
        if total_s > 0:
            d_score = {k: v / total_s for k, v in d_score.items()}

        # d_staleness: proportional to instance staleness
        total_st = sum(r.staleness for r in instances)
        if total_st > 0:
            d_stale = {r.level_id: r.staleness / total_st for r in instances}
        else:
            d_stale = {r.level_id: 1.0 / len(instances) for r in instances}

        # Additive mixture: P(φ) = (1-ρ) * d_score(φ) + ρ * d_staleness(φ)
        weights = [(1.0 - rho) * d_score[r.level_id] + rho * d_stale[r.level_id]
                   for r in instances]

        total = sum(weights)
        if total <= 0:
            return self._rng.choice(instances)

        return self._rng.choices(instances, weights=weights, k=1)[0]

    def _select_instance_uniform(self, category: str) -> LevelRecord | None:
        """Least-visited uniform control used by ``simple_path``.

        Unlike PLR/UCB, this selector deliberately ignores reward and
        learnability.  Selecting among minimum-visit records realizes uniform
        environment exposure within each semantic category; seeded tie breaks
        preserve reproducibility.  Unscored materialized levels are eligible
        because the simple control trains directly rather than using PLR-perp
        admission.
        """
        eligible_ids = self._simple_eligible_level_ids
        instances = [
            record
            for record in self._instances(category)
            if eligible_ids is None or record.level_id in eligible_ids
            if record.level_id not in self._pending_replay_ids
        ]
        if not instances:
            # A row batch may contain more slots per category than distinct
            # environments. Reuse the least-visited level rather than turning a
            # uniform training control into an implicit generation curriculum.
            instances = [
                record
                for record in self._instances(category)
                if eligible_ids is None or record.level_id in eligible_ids
            ]
        if not instances:
            return None
        min_visits = min(record.n_visits for record in instances)
        tied = sorted(
            (record for record in instances if record.n_visits == min_visits),
            key=lambda record: record.level_id,
        )
        return self._rng.choice(tied)

    def set_simple_eligible_levels(self, level_ids: set[str]) -> None:
        """Install the bridge-validated simple curriculum inventory.

        The set is derived deterministically from task transition lengths on
        disk and intentionally is not checkpoint state. It is recomputed from
        the runtime pool before checkpoint restoration.
        """
        with self._lock:
            self._simple_eligible_level_ids = {str(level_id) for level_id in level_ids}

    # ── UCB selection ─────────────────────────────────────────────
    #
    # The exploit term uses the RANK PERCENTILE of the score, not the raw
    # score (PLR's canonical rank prioritization, Jiang et al. 2021). Raw
    # learnability lives on an unstable ~[0, 0.15] scale while the visit
    # bonus is O(1): measured at step 125 the explore term was 57x the
    # exploit term and the n_visits 1->2 bonus gap (0.233) exceeded the
    # maximum observed learnability (0.146), so raw-score UCB degenerated
    # into a pure least-visited round-robin (max n_visits=2 after 250
    # selections) and never exploited learnable levels. Rank percentiles are
    # scale-free by construction: exploit spans [0, 1], commensurate with
    # the explore term, with no tunable normalisation constant.

    @staticmethod
    def _rank_percentiles(values: list[float]) -> list[float]:
        """Midrank percentile in [0, 1] per value (ties share their mean rank)."""
        n = len(values)
        if n <= 1:
            return [0.5] * n
        order = sorted(range(n), key=lambda i: values[i])
        pct = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            mid = ((i + j) / 2.0) / (n - 1)
            for k in range(i, j + 1):
                pct[order[k]] = mid
            i = j + 1
        return pct

    @staticmethod
    def _percentile(values: list[int], quantile: float) -> float:
        """Linearly interpolated percentile for score-age telemetry."""
        if not values:
            return 0.0
        ordered = sorted(values)
        position = max(0.0, min(1.0, quantile)) * (len(ordered) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return float(ordered[lower])
        fraction = position - lower
        return float(
            ordered[lower] * (1.0 - fraction)
            + ordered[upper] * fraction
        )

    def _select_category_ucb(
        self, excluded: set[str] | None = None
    ) -> str:
        """UCB: c_t = argmax_c [ rank(s(c)) + β_c √(log(t+1) / (n_c+1)) ]
        where s(c) = mean_{φ ∈ B_c} s(φ)  (buffer aggregation).

        ``excluded`` implements batch-aware pending pulls.  Exploit ranks remain
        global; only the deterministic argmax eligibility is restricted.
        """
        if not self.categories:
            return "default"

        t = self.iter_count
        beta = self.config.ucb_beta_category
        exploits = self._rank_percentiles(
            [self._category_score(c) for c in self.categories])
        excluded = excluded or set()
        eligible = {c for c in self.categories if c not in excluded}
        if not eligible:
            # More slots than categories: begin another coverage cycle rather
            # than failing or returning a non-catalog sentinel.
            eligible = set(self.categories)

        best_cat = self.categories[0]
        best_ucb = -1.0
        for c, exploit in zip(self.categories, exploits):
            if c not in eligible:
                continue
            n_c = self.category_select_counts.get(c, 0)
            explore = beta * math.sqrt(math.log(t + 1) / (n_c + 1))
            ucb = exploit + explore
            if ucb > best_ucb:
                best_ucb = ucb
                best_cat = c
        return best_cat

    def _category_target_distribution(self) -> dict[str, float]:
        """Declared semantic-context distribution (uniform by default)."""
        configured = self.config.category_target_prior or {}
        unknown = set(configured) - set(self.categories)
        if unknown:
            raise ValueError(
                "category_target_prior contains unknown categories: "
                f"{sorted(unknown)}"
            )
        weights = {
            c: float(configured.get(c, 1.0 if not configured else 0.0))
            for c in self.categories
        }
        if any(not math.isfinite(v) or v <= 0.0 for v in weights.values()):
            bad = sorted(
                c
                for c, v in weights.items()
                if not math.isfinite(v) or v <= 0.0
            )
            raise ValueError(
                "category_target_prior must assign positive mass to every "
                f"category; missing/non-positive={bad}"
            )
        total = sum(weights.values())
        return {c: weights[c] / total for c in self.categories}

    def _select_from_target_prior(
        self,
        counts: dict[str, int],
        excluded: set[str] | None = None,
    ) -> str:
        """Weighted-deficit realization of the declared semantic prior."""
        prior = self._category_target_distribution()
        excluded = excluded or set()
        eligible = [c for c in self.categories if c not in excluded]
        if not eligible:
            eligible = list(self.categories)
        next_total = sum(counts.values()) + 1
        deficits = {
            c: next_total * prior[c] - counts.get(c, 0)
            for c in eligible
        }
        max_deficit = max(deficits.values())
        tied = sorted(
            c for c, deficit in deficits.items()
            if math.isclose(deficit, max_deficit, rel_tol=0.0, abs_tol=1e-12)
        )
        return self._rng.choice(tied)

    def _select_category_target_prior(
        self, excluded: set[str] | None = None
    ) -> str:
        """Stratified category selection for the hierarchical ablation."""
        return self._select_from_target_prior(
            self.category_select_counts, excluded
        )

    def _select_generation_category(self) -> str:
        """Select a category while accounting for in-round reservations.

        Flat replay exposure is deliberately excluded from this counter.  With
        the default uniform prior, any prefix differs by at most one generated
        environment across categories (up to randomized tie order).
        """
        reserved_counts = dict(self.category_generation_counts)
        for category in self._pending_generation_reservations.values():
            reserved_counts[category] = reserved_counts.get(category, 0) + 1
        return self._select_from_target_prior(reserved_counts)

    def _select_instance_ucb(self, category: str) -> LevelRecord | None:
        """UCB: φ_t = argmax_φ [ rank(s(φ)) + β_φ √(log(N_c+1) / (n_φ+1)) ]"""
        # Strict PLR-perp: an unscored preload is not a replay candidate.
        instances = self._instances(category, scored=True)
        instances = [
            r for r in instances if r.level_id not in self._pending_replay_ids
        ]
        if not instances:
            return None
        if len(instances) == 1:
            return instances[0]

        beta = self.config.ucb_beta_instance
        n_total = sum(r.n_visits for r in instances)
        exploits = self._rank_percentiles([r.score for r in instances])

        best_inst = instances[0]
        best_ucb = -1.0
        for r, exploit in zip(instances, exploits):
            explore = beta * math.sqrt(math.log(n_total + 1) / (r.n_visits + 1))
            ucb = exploit + explore
            if ucb > best_ucb:
                best_ucb = ucb
                best_inst = r
        return best_inst

    # ── Non-stationary discounted UCB selection ──────────────────

    @staticmethod
    def _discounted_stats(
        count: float,
        reward_sum: float,
        last_round: int,
        current_round: int,
        gamma: float,
    ) -> tuple[float, float]:
        """Lazily decay sufficient statistics in global trainer time."""
        age = max(int(current_round) - int(last_round), 0)
        if age == 0:
            return float(count), float(reward_sum)
        factor = float(gamma) ** age
        return float(count) * factor, float(reward_sum) * factor

    def _category_discounted_stats(self, category: str) -> tuple[float, float]:
        return self._discounted_stats(
            self.category_ducb_count.get(category, 0.0),
            self.category_ducb_reward_sum.get(category, 0.0),
            self.category_ducb_last_round.get(category, 0),
            self.round_count,
            1.0 if self.config.replay_selector == "stationary_ucb"
            else self.config.ucb_discount_category,
        )

    def _instance_discounted_stats(
        self, record: LevelRecord
    ) -> tuple[float, float]:
        return self._discounted_stats(
            record.ducb_count,
            record.ducb_reward_sum,
            record.ducb_last_round,
            self.round_count,
            1.0 if self.config.replay_selector == "stationary_ucb"
            else self.config.ucb_discount_instance,
        )

    def _discounted_ucb_index(
        self,
        count: float,
        reward_sum: float,
        total_count: float,
        beta: float,
        *,
        pending_count: int = 0,
    ) -> tuple[float, float, float]:
        """Return (index, empirical mean, exploration bonus).

        A category with no completed feedback receives infinite optimism once.
        A pending pull temporarily makes it finite, yielding soft batch diversity
        without a category quota.
        """
        eps = self.config.ucb_epsilon
        effective_count = float(count) + max(int(pending_count), 0)
        if effective_count <= eps:
            return math.inf, 0.0, math.inf
        mean = float(reward_sum) / max(float(count), eps) if count > eps else 0.0
        bonus = float(beta) * math.sqrt(
            math.log1p(max(float(total_count), 0.0)) / effective_count
        )
        return mean + bonus, mean, bonus

    def _seeded_argmax(self, values: dict[str, float]) -> str:
        """Seeded tie-breaking for reproducible optimistic selection."""
        if not values:
            raise ValueError("cannot argmax an empty mapping")
        best = max(values.values())
        if math.isinf(best):
            tied = sorted(k for k, value in values.items() if math.isinf(value))
        else:
            tied = sorted(
                k
                for k, value in values.items()
                if math.isclose(value, best, rel_tol=0.0, abs_tol=1e-12)
            )
        return self._rng.choice(tied)

    def _select_category_discounted_ucb(self) -> str | None:
        """Select a replay category from direct, globally discounted feedback."""
        eligible: list[str] = []
        for category in self.categories:
            candidates = [
                record
                for record in self._instances(category, scored=True)
                if record.level_id not in self._pending_replay_ids
            ]
            if candidates:
                eligible.append(category)
        if not eligible:
            return None

        stats = {
            category: self._category_discounted_stats(category)
            for category in eligible
        }
        actual_total = sum(count for count, _ in stats.values())
        pending_total = sum(
            self._pending_category_pull_counts.get(category, 0)
            for category in eligible
        )
        total = actual_total + pending_total
        indices: dict[str, float] = {}
        telemetry: dict[str, dict[str, float]] = {}
        for category in eligible:
            count, reward_sum = stats[category]
            pending = self._pending_category_pull_counts.get(category, 0)
            index, mean, bonus = self._discounted_ucb_index(
                count,
                reward_sum,
                total,
                self.config.ucb_beta_category,
                pending_count=pending,
            )
            indices[category] = index
            telemetry[category] = {
                "count": count,
                "mean": mean,
                "bonus": bonus,
                "index": index,
                "pending": float(pending),
            }
        self._last_category_ducb = telemetry
        category = self._seeded_argmax(indices)
        self._pending_category_pull_counts[category] = (
            self._pending_category_pull_counts.get(category, 0) + 1
        )
        self._selected_batch_categories.append(category)
        return category

    def _select_instance_discounted_ucb(
        self, category: str
    ) -> LevelRecord | None:
        """Select a distinct replay environment via local discounted UCB."""
        instances = [
            record
            for record in self._instances(category, scored=True)
            if record.level_id not in self._pending_replay_ids
        ]
        if not instances:
            return None
        stats = {
            record.level_id: self._instance_discounted_stats(record)
            for record in instances
        }
        total = sum(count for count, _ in stats.values())
        indices: dict[str, float] = {}
        telemetry: dict[str, dict[str, float]] = {}
        for record in instances:
            count, reward_sum = stats[record.level_id]
            index, mean, bonus = self._discounted_ucb_index(
                count,
                reward_sum,
                total,
                self.config.ucb_beta_instance,
            )
            indices[record.level_id] = index
            telemetry[record.level_id] = {
                "count": count,
                "mean": mean,
                "bonus": bonus,
                "index": index,
            }
        self._last_instance_ducb = telemetry
        selected_id = self._seeded_argmax(indices)
        return self.buffer[selected_id]

    def _select_hierarchical_replay(self) -> LevelRecord | None:
        selector = self.config.replay_selector
        if selector in {"discounted_ucb", "stationary_ucb"}:
            category = self._select_category_discounted_ucb()
            return self._select_instance_discounted_ucb(category) if category else None

        eligible = [
            record for record in self._instances(scored=True)
            if record.level_id not in self._pending_replay_ids
        ]
        if not eligible:
            return None
        if selector == "staleness":
            selected = self._seeded_argmax({
                record.level_id: self.iter_count - record.last_seen for record in eligible
            })
            return self.buffer[selected]
        category = self._rng.choice(sorted({record.category for record in eligible}))
        return self._rng.choice([record for record in eligible if record.category == category])

    def _update_discounted_instance(
        self, record: LevelRecord, observation: float
    ) -> None:
        count, reward_sum = self._instance_discounted_stats(record)
        record.ducb_count = count + 1.0
        record.ducb_reward_sum = reward_sum + float(observation)
        record.ducb_last_round = self.round_count

    def _update_discounted_category(
        self, category: str, observation: float
    ) -> None:
        count, reward_sum = self._category_discounted_stats(category)
        self.category_ducb_count[category] = count + 1.0
        self.category_ducb_reward_sum[category] = reward_sum + float(observation)
        self.category_ducb_last_round[category] = self.round_count

    # ── Staleness updates ──────────────────────────────────────────

    def _update_staleness(self, selected_category: str, selected_env_id: str | None):
        """Update staleness for categories and instances after each round."""
        # Category staleness
        for c in self.categories:
            if c == selected_category:
                self.category_staleness[c] = 0
                self.category_select_counts[c] = self.category_select_counts.get(c, 0) + 1
            else:
                self.category_staleness[c] = self.category_staleness.get(c, 0) + 1

        # Instance staleness
        for r in self.buffer.values():
            if r.level_id == selected_env_id:
                r.staleness = 0
            else:
                r.staleness += 1

    # ── Public API ──────────────────────────────────────────────────

    def _adaptive_replay_signal(self) -> float:
        """Return the bounded controller signal for adaptive replay.

        The legacy capacity controller only reaches its maximum after the
        entire replay buffer is populated.  That is unsuitable for short RL
        budgets when ``buffer_capacity`` is much larger than the number of
        level proposals.  The frontier controller instead measures whether
        the *currently scored* curriculum contains learnable tasks.  PLR/UCB
        still chooses which task to replay; this signal controls only the
        global replay-vs-discovery budget.
        """
        scored = self._instances(scored=True)
        if self.config.adaptive_replay_strategy == "gradient_support":
            if not scored:
                return 0.0
            # ``record.score`` follows ``level_score_mode``. Unlike mean reward,
            # its selected positive-advantage estimator is zero when every
            # rollout in a group receives the same value -- exactly the
            # condition under which that GRPO outcome has no learning signal.
            signal = sum(
                float(r.score >= self.config.gradient_support_eps) for r in scored
            ) / len(scored)
        elif self.config.adaptive_replay_strategy == "frontier":
            if not scored:
                return 0.0
            signal = sum(frontier(r.reward_latest) for r in scored) / len(scored)
        else:
            signal = len(scored) / max(self.config.buffer_capacity, 1)
        return max(0.0, min(1.0, float(signal)))

    def _current_replay_probability(self) -> float:
        if not self.config.adaptive_replay:
            return max(0.0, min(1.0, float(self.config.replay_prob)))
        signal = self._adaptive_replay_signal()
        return (
            self.config.replay_prob_min
            + (self.config.replay_prob_max - self.config.replay_prob_min) * signal
        )

    def propose(self) -> dict[str, Any]:
        """Return the next level for the trainer."""
        with self._lock:
            self.iter_count += 1

            if self.config.curriculum_mode == "simple_path":
                # Exact uniform category allocation: weighted deficit keeps
                # every prefix within one selection of every other category.
                # Within a category, visit levels least-first and ignore all
                # learned scores.  ``mode=simple`` tells the bridge to expose
                # actor gradient immediately, including on first visit.
                category = self._select_category_target_prior(
                    self._pending_categories
                )
                self._pending_categories.add(category)
                instance = self._select_instance_uniform(category)
                if instance is not None:
                    self._pending_replay_ids.add(instance.level_id)
                    self._selected_batch_categories.append(category)
                    self._update_staleness(category, instance.level_id)
                    return {
                        "mode": "simple",
                        "category": instance.category,
                        "category_name": self._category_label.get(
                            instance.category, instance.category
                        ),
                        "difficulty": dict(instance.difficulty),
                        "env_id": instance.level_id,
                        "ui_structure_path": instance.ui_path,
                    }

                # A catalog category with no materialized level is filled from
                # the normal generation pool. UEDBridge commits it
                # transactionally and exposes it as a direct-train simple row.
                result = self._propose_new_in_category(category)
                self._pending_generation_reservations[
                    str(result["env_id"])
                ] = category
                self._update_staleness(category, result.get("env_id"))
                return result

            materialised = len(self._instances())
            scored_materialised = len(self._instances(scored=True))
            warm = scored_materialised >= self.config.warmup_levels

            if not warm:
                existing = self._propose_unscored_existing()
                if existing is not None:
                    return existing
                return self._propose_random()

            # Adaptive replay probability
            replay_prob = self._current_replay_probability()

            # Flat application-level PLR: make the replay/new decision before
            # category selection. Replay competes globally across scored envs;
            # semantic category is consulted only when introducing a new env.
            if self.config.sampling_scope == "flat":
                if self._rng.random() < replay_prob:
                    instance = self._select_instance(category=None)
                    if instance is not None:
                        assert instance.n_visits > 0, (
                            "unscored level selected for flat replay"
                        )
                        self._selected_replay_score_ages.append(
                            max(
                                self.round_count - instance.last_scored_round,
                                0,
                            )
                        )
                        self._pending_replay_ids.add(instance.level_id)
                        self._update_staleness(
                            instance.category, instance.level_id
                        )
                        return {
                            "mode": "replay",
                            "category": instance.category,
                            "category_name": self._category_label.get(
                                instance.category, instance.category
                            ),
                            "difficulty": dict(instance.difficulty),
                            "env_id": instance.level_id,
                            "ui_structure_path": instance.ui_path,
                        }

                category = self._select_generation_category()
                result = self._propose_new_in_category(category)
                self._pending_generation_reservations[
                    str(result["env_id"])
                ] = category
                self._update_staleness(category, result.get("env_id"))
                return result

            # Hierarchical discounted UCB: decide replay before choosing a
            # category.  Replay uses direct category->environment D-UCB;
            # candidate generation remains on the declared target prior.
            if self.config.use_ucb and self.config.ucb_variant == "discounted":
                if self._rng.random() < replay_prob:
                    instance = self._select_hierarchical_replay()
                    if instance is not None:
                        assert instance.n_visits > 0, (
                            "unscored level selected for discounted replay"
                        )
                        self._selected_replay_score_ages.append(
                            max(
                                self.round_count
                                - instance.last_scored_round,
                                0,
                            )
                        )
                        self._pending_replay_ids.add(instance.level_id)
                        self._pending_category_feedback[
                            instance.level_id
                        ] = instance.category
                        self._update_staleness(
                            instance.category, instance.level_id
                        )
                        return {
                            "mode": "replay",
                            "category": instance.category,
                            "category_name": self._category_label.get(
                                instance.category, instance.category
                            ),
                            "difficulty": dict(instance.difficulty),
                            "env_id": instance.level_id,
                            "ui_structure_path": instance.ui_path,
                        }

                category = self._select_generation_category()
                if warm and self._rng.random() < self.config.edit_prob:
                    result = self._propose_edit_in_category(category)
                else:
                    result = self._propose_new_in_category(category)
                self._pending_generation_reservations[
                    str(result["env_id"])
                ] = category
                self._update_staleness(category, result.get("env_id"))
                return result

            # Step 1: Select category
            if self.config.category_sampling == "target_prior":
                category = self._select_category_target_prior(
                    self._pending_categories
                )
                self._pending_categories.add(category)
            elif self.config.use_ucb:
                category = self._select_category_ucb(self._pending_categories)
                self._pending_categories.add(category)
            else:
                category = self._select_category()

            # Step 2: Path decision
            if self._rng.random() < replay_prob:
                # Replay path: select instance from buffer within category
                if self.config.use_ucb:
                    instance = self._select_instance_ucb(category)
                else:
                    instance = self._select_instance(category)
                if instance is not None:
                    assert instance.n_visits > 0, (
                        "unscored level selected for replay"
                    )
                    self._pending_replay_ids.add(instance.level_id)
                    self._update_staleness(category, instance.level_id)
                    return {
                        "mode": "replay",
                        "category": instance.category,
                        "category_name": self._category_label.get(
                            instance.category, instance.category),
                        "difficulty": dict(instance.difficulty),
                        "env_id": instance.level_id,
                        "ui_structure_path": instance.ui_path,
                    }
                # No instances in this category → fall through to new

            # After the scored warmup is complete, a new-path decision must
            # reach the generated ENV_POOL.  Draining every remaining unscored
            # preload first can starve the generated curriculum for the entire
            # run when replay_prob is high.  Unscored preloads remain inert and
            # can never replay; only the initial warmup consumes them.
            # New generated env path (or edit).
            if warm and self._rng.random() < self.config.edit_prob:
                result = self._propose_edit_in_category(category)
            else:
                result = self._propose_new_in_category(category)

            self._update_staleness(category, result.get("env_id"))
            return result

    def report_result(
        self,
        env_id: str,
        reward: float,
        category: str,
        learning_signal: float | None = None,
        component_learning_signal: float | None = None,
        components: dict[str, float] | None = None,
    ) -> None:
        """Update this level's score with the latest rollout observation.

        PLR/stationary UCB retain raw score replacement. Discounted UCB also
        updates the selected environment's sufficient statistics; its category
        receives the same direct observation only when that category selected
        the environment on the replay path.
        """
        with self._lock:
            self._pending_score_ids.discard(env_id)
            self._pending_replay_ids.discard(env_id)
            record = self.buffer.get(env_id)
            if record is None:
                return
            reported_category = resolve_category_slug(self.catalog, category)
            if reported_category != record.category:
                raise ValueError(
                    "reported category does not match registered environment: "
                    f"env_id={env_id!r}, reported={reported_category!r}, "
                    f"registered={record.category!r}"
                )

            record.total_reward += reward
            record.num_episodes += 1
            record.max_reward = max(record.max_reward, reward)
            record.n_visits += 1
            record.last_seen = self.iter_count
            record.last_scored_round = self.round_count
            record.reward_latest = float(reward)

            if learning_signal is not None:
                record.learnability = float(learning_signal)
            if component_learning_signal is not None:
                record.component_learnability = float(component_learning_signal)
            if components:
                record.component_latest = {
                    str(k): float(v)
                    for k, v in components.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }

            if self.config.level_score_mode == "episode":
                record.score = record.learnability
            else:
                record.score = max(
                    record.learnability, record.component_learnability
                )

            if self.config.use_ucb and self.config.ucb_variant == "discounted":
                observation = float(record.score)
                if (
                    not math.isfinite(observation)
                    or observation < -1e-8
                    or observation > 1.0 + 1e-8
                ):
                    raise ValueError(
                        "discounted UCB requires a finite curriculum score in "
                        f"[0,1], got {observation!r} for {env_id}"
                    )
                observation = max(0.0, min(1.0, observation))
                self._update_discounted_instance(record, observation)

                feedback_category = self._pending_category_feedback.pop(
                    env_id, None
                )
                if feedback_category is not None:
                    if feedback_category != record.category:
                        raise RuntimeError(
                            "discounted-UCB reservation category mismatch: "
                            f"env_id={env_id!r}, reserved={feedback_category!r}, "
                            f"registered={record.category!r}"
                        )
                    pending = self._pending_category_pull_counts.get(
                        feedback_category, 0
                    )
                    if pending <= 1:
                        self._pending_category_pull_counts.pop(
                            feedback_category, None
                        )
                    else:
                        self._pending_category_pull_counts[
                            feedback_category
                        ] = pending - 1
                    self._update_discounted_category(
                        feedback_category, observation
                    )
            self._evict_to_capacity()

    def register_env(
        self,
        env_id: str,
        category: str,
        difficulty: dict[str, Any],
        ui_structure_path: str,
        *,
        parent_id: str | None = None,
        mutation_type: str | None = None,
        quality_score: float | None = None,
    ) -> None:
        """Register a newly materialized environment into the buffer.

        A new environment is admitted provisionally even when the replay
        buffer is full.  Its mandatory score-only rollout runs first, and
        ``report_result`` then prunes the lowest scored non-pending level.
        """
        with self._lock:
            category = resolve_category_slug(self.catalog, category)
            existing = self.buffer.get(env_id)
            if existing is not None:
                existing.ui_path = ui_structure_path
                existing.difficulty = dict(difficulty)
                if parent_id is not None:
                    existing.parent_id = parent_id
                if mutation_type is not None:
                    existing.mutation_type = mutation_type
                if quality_score is not None:
                    existing.quality_score = float(quality_score)
                return

            # Ensure category staleness tracking
            if category not in self.category_staleness:
                self.category_staleness[category] = 0

            parent_depth = 0
            if parent_id is not None and parent_id in self.buffer:
                parent_depth = self.buffer[parent_id].chain_depth + 1
            record = LevelRecord(
                level_id=env_id,
                category=category,
                difficulty=dict(difficulty),
                ui_path=ui_structure_path,
                quality_score=float(quality_score or 0.0),
                parent_id=parent_id,
                mutation_type=mutation_type,
                chain_depth=parent_depth,
            )
            self.buffer[env_id] = record

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            if not self.buffer:
                return {
                    "curriculum_mode": self.config.curriculum_mode,
                    "buffer_size": 0,
                    "materialised": 0,
                    "scored_materialised": 0,
                    "unscored_materialised": 0,
                    "pending_score": 0,
                    "mean_score": 0.0,
                    "level_score_mode": self.config.level_score_mode,
                    "sampling_scope": self.config.sampling_scope,
                    "score_age_count": 0,
                    "score_age_mean": 0.0,
                    "score_age_p50": 0.0,
                    "score_age_p90": 0.0,
                    "score_age_max": 0.0,
                    "buffer_score_age_count": 0,
                    "buffer_score_age_mean": 0.0,
                    "buffer_score_age_p50": 0.0,
                    "buffer_score_age_p90": 0.0,
                    "buffer_score_age_max": 0.0,
                    "category_generation_counts": dict(
                        self.category_generation_counts
                    ),
                    "ucb_variant": self.config.ucb_variant,
                    "ucb_discount_category": self.config.ucb_discount_category,
                    "ucb_discount_instance": self.config.ucb_discount_instance,
                    "curriculum_score_mode": self.config.curriculum_score_mode,
                    "ducb_observed_categories": 0,
                    "ducb_category_effective_count_mean": 0.0,
                    "ducb_category_mean_mean": 0.0,
                    "batch_category_unique": 0,
                    "batch_category_entropy": 0.0,
                    "batch_category_max_frac": 0.0,
                    "ducb_selected_category_mean": 0.0,
                    "ducb_selected_category_bonus": 0.0,
                    "ducb_selected_category_index": 0.0,
                    "top_levels": [],
                }
            ranked = sorted(self.buffer.values(), key=lambda r: r.score, reverse=True)
            top = [
                {
                    "level_id": r.level_id,
                    "category": r.category,
                    "score": round(r.score, 4),
                    "learnability": round(r.learnability, 4),
                    "component_learnability": round(r.component_learnability, 4),
                    "reward_latest": round(r.reward_latest, 4),
                    "app_entry": round(r.component_latest.get("app_entry", 0.0), 4),
                    "target_reach": round(r.component_latest.get("target_reach", 0.0), 4),
                    "complete_correct": round(r.component_latest.get("complete_correct", 0.0), 4),
                    "wrong_complete": round(r.component_latest.get("wrong_complete", 0.0), 4),
                    "frontier": round(frontier(r.reward_latest), 4),
                    "quality_score": round(r.quality_score, 4),
                    "staleness": r.staleness,
                    "score_age": max(
                        self.round_count - r.last_scored_round, 0
                    ),
                    "n_visits": r.n_visits,
                }
                for r in ranked[:5]
            ]
            materialised = sum(1 for r in self.buffer.values() if r.ui_path is not None)
            scored_materialised = sum(
                1
                for r in self.buffer.values()
                if r.ui_path is not None and r.n_visits > 0
            )
            unscored_materialised = materialised - scored_materialised
            adaptive_signal = self._adaptive_replay_signal()
            cur_replay_prob = self._current_replay_probability()

            cat_scores = {
                c: round(self._category_score(c), 4)
                for c in self.categories
            }

            buf = list(self.buffer.values())
            scored_buf = [r for r in buf if r.n_visits > 0]
            score_ages = [
                max(self.round_count - r.last_scored_round, 0)
                for r in scored_buf
            ]
            selected_score_ages = list(self._selected_replay_score_ages)
            batch_category_counts: dict[str, int] = {}
            for category in self._selected_batch_categories:
                batch_category_counts[category] = (
                    batch_category_counts.get(category, 0) + 1
                )
            batch_category_total = sum(batch_category_counts.values())
            batch_category_entropy = 0.0
            if batch_category_total > 0:
                for count in batch_category_counts.values():
                    probability = count / batch_category_total
                    batch_category_entropy -= probability * math.log(probability)

            selected_category_metrics = {
                "mean": 0.0,
                "bonus": 0.0,
                "index": 0.0,
            }
            if self._selected_batch_categories:
                last_selected_category = self._selected_batch_categories[-1]
                selected_category_metrics.update(
                    self._last_category_ducb.get(last_selected_category, {})
                )

            category_ducb_snapshot: dict[str, dict[str, float]] = {}
            for category in self.categories:
                count, reward_sum = self._category_discounted_stats(category)
                category_ducb_snapshot[category] = {
                    "count": count,
                    "mean": reward_sum / count if count > self.config.ucb_epsilon else 0.0,
                }
            observed_category_ducb = [
                values
                for values in category_ducb_snapshot.values()
                if values["count"] > self.config.ucb_epsilon
            ]
            mean_reward_latest = sum(r.reward_latest for r in buf) / len(buf)
            mean_frontier = sum(frontier(r.reward_latest) for r in buf) / len(buf)
            mean_quality = sum(r.quality_score for r in buf) / len(buf)
            mean_component_learnability = (
                sum(getattr(r, "component_learnability", 0.0) for r in buf)
                / len(buf)
            )
            gradient_supported = sum(
                1 for r in buf
                if (
                    r.n_visits > 0
                    and r.learnability >= self.config.gradient_support_eps
                )
            )
            mutated = [
                r for r in buf
                if r.parent_id is not None and r.mutation_type is not None
            ]
            scored_mutated = [r for r in mutated if r.n_visits > 0]
            informative_mutated = [
                r for r in scored_mutated
                if r.learnability >= self.config.gradient_support_eps
            ]
            replayed_mutated = [r for r in scored_mutated if r.n_visits > 1]

            def _mean_component(key: str) -> float:
                return sum(
                    getattr(r, "component_latest", {}).get(key, 0.0)
                    for r in buf
                ) / len(buf)

            return {
                "curriculum_mode": self.config.curriculum_mode,
                "buffer_size": len(self.buffer),
                "materialised": materialised,
                "scored_materialised": scored_materialised,
                "unscored_materialised": unscored_materialised,
                "pending_score": len(self._pending_score_ids),
                "pending_replay": len(self._pending_replay_ids),
                "pending_categories": len(self._pending_categories),
                "mean_score": sum(r.score for r in buf) / len(buf),
                "mean_learnability": sum(r.learnability for r in buf) / len(buf),
                "mean_component_learnability": round(mean_component_learnability, 4),
                "mean_app_entry": round(_mean_component("app_entry"), 4),
                "mean_target_reach": round(_mean_component("target_reach"), 4),
                "mean_complete_correct": round(_mean_component("complete_correct"), 4),
                "mean_wrong_complete": round(_mean_component("wrong_complete"), 4),
                "mean_reward_latest": round(mean_reward_latest, 4),
                "mean_frontier": round(mean_frontier, 4),
                "mean_quality_score": round(mean_quality, 4),
                "replay_prob": round(cur_replay_prob, 3),
                "adaptive_replay_strategy": self.config.adaptive_replay_strategy,
                "adaptive_replay_signal": round(adaptive_signal, 4),
                "gradient_support_eps": self.config.gradient_support_eps,
                "gradient_supported_levels": gradient_supported,
                "mutation_levels": len(mutated),
                "mutation_scored_levels": len(scored_mutated),
                "mutation_informative_levels": len(informative_mutated),
                "mutation_informative_yield": (
                    len(informative_mutated) / max(len(scored_mutated), 1)
                ),
                "mutation_replayed_levels": len(replayed_mutated),
                "mutation_replay_yield": (
                    len(replayed_mutated) / max(len(scored_mutated), 1)
                ),
                "level_score_mode": self.config.level_score_mode,
                "sampling_scope": self.config.sampling_scope,
                "ucb_variant": self.config.ucb_variant,
                "ucb_discount_category": self.config.ucb_discount_category,
                "ucb_discount_instance": self.config.ucb_discount_instance,
                "curriculum_score_mode": self.config.curriculum_score_mode,
                "ducb_observed_categories": len(observed_category_ducb),
                "ducb_category_effective_count_mean": (
                    sum(row["count"] for row in observed_category_ducb)
                    / max(len(observed_category_ducb), 1)
                ),
                "ducb_category_mean_mean": (
                    sum(row["mean"] for row in observed_category_ducb)
                    / max(len(observed_category_ducb), 1)
                ),
                "batch_category_unique": len(batch_category_counts),
                "batch_category_entropy": batch_category_entropy,
                "batch_category_max_frac": (
                    max(batch_category_counts.values(), default=0)
                    / max(batch_category_total, 1)
                ),
                "ducb_selected_category_mean": float(
                    selected_category_metrics.get("mean", 0.0)
                ),
                "ducb_selected_category_bonus": float(
                    selected_category_metrics.get("bonus", 0.0)
                ),
                "ducb_selected_category_index": float(
                    selected_category_metrics.get("index", 0.0)
                ),
                "category_ducb": category_ducb_snapshot,
                # ``score_age_*`` is the age distribution actually consumed by
                # this round's replay selector. Whole-buffer ages are logged
                # separately so stale inventory cannot masquerade as selected
                # curriculum exposure.
                "score_age_count": len(selected_score_ages),
                "score_age_mean": (
                    sum(selected_score_ages)
                    / max(len(selected_score_ages), 1)
                ),
                "score_age_p50": self._percentile(
                    selected_score_ages, 0.5
                ),
                "score_age_p90": self._percentile(
                    selected_score_ages, 0.9
                ),
                "score_age_max": max(selected_score_ages, default=0),
                "buffer_score_age_count": len(score_ages),
                "buffer_score_age_mean": (
                    sum(score_ages) / max(len(score_ages), 1)
                ),
                "buffer_score_age_p50": self._percentile(score_ages, 0.5),
                "buffer_score_age_p90": self._percentile(score_ages, 0.9),
                "buffer_score_age_max": max(score_ages, default=0),
                "category_scores": cat_scores,
                "category_staleness": dict(self.category_staleness),
                "category_select_counts": dict(self.category_select_counts),
                "category_generation_counts": dict(
                    self.category_generation_counts
                ),
                "use_ucb": self.config.use_ucb,
                "category_sampling": self.config.category_sampling,
                "top_levels": top,
            }

    def save(self, path: str | Path) -> None:
        state = {
            "state_version": 3,
            "curriculum_mode": self.config.curriculum_mode,
            "iter_count": self.iter_count,
            "round_count": self.round_count,
            "level_counter": self._level_counter,
            "rng_seed": self.config.seed,
            "rng_state": self._rng.getstate(),
            "category_staleness": dict(self.category_staleness),
            "category_select_counts": dict(self.category_select_counts),
            "category_generation_counts": dict(
                self.category_generation_counts
            ),
            "category_ducb_count": dict(self.category_ducb_count),
            "category_ducb_reward_sum": dict(
                self.category_ducb_reward_sum
            ),
            "category_ducb_last_round": dict(
                self.category_ducb_last_round
            ),
            "ducb_contract": {
                "schema_version": 1,
                "variant": self.config.ucb_variant,
                "discount_category": self.config.ucb_discount_category,
                "discount_instance": self.config.ucb_discount_instance,
                "reward_source": self.config.curriculum_score_mode,
                "time_unit": "trainer_round",
            },
            "category_learnability_ewma": dict(self.category_learnability_ewma),  # legacy compat
            "buffer": {
                k: {
                    "level_id": v.level_id,
                    "category": v.category,
                    "difficulty": v.difficulty,
                    "ui_path": v.ui_path,
                    "score": v.score,
                    "learnability": v.learnability,
                    "reward_latest": v.reward_latest,
                    "staleness": v.staleness,
                    "last_seen": v.last_seen,
                    "last_scored_round": v.last_scored_round,
                    "n_visits": v.n_visits,
                    "ducb_count": v.ducb_count,
                    "ducb_reward_sum": v.ducb_reward_sum,
                    "ducb_last_round": v.ducb_last_round,
                    "total_reward": v.total_reward,
                    "num_episodes": v.num_episodes,
                    "max_reward": v.max_reward,
                    "quality_score": v.quality_score,
                    "component_learnability": v.component_learnability,
                    "component_latest": dict(v.component_latest),
                    "parent_id": v.parent_id,
                    "mutation_type": v.mutation_type,
                    "chain_depth": v.chain_depth,
                }
                for k, v in self.buffer.items()
            },
        }
        Path(path).write_text(json.dumps(state, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        saved_mode = str(state.get("curriculum_mode", "adaptive"))
        if saved_mode != self.config.curriculum_mode:
            raise ValueError(
                "curriculum_mode checkpoint mismatch: "
                f"checkpoint={saved_mode!r} "
                f"runtime={self.config.curriculum_mode!r}"
            )
        if (
            self.config.use_ucb
            and self.config.ucb_variant == "discounted"
            and int(state.get("state_version", 0)) < 3
        ):
            raise ValueError(
                "discounted UCB cannot resume a teacher state without "
                "version-3 discounted sufficient statistics"
            )
        if self.config.use_ucb and self.config.ucb_variant == "discounted":
            contract = state.get("ducb_contract")
            expected = {
                "schema_version": 1,
                "variant": "discounted",
                "discount_category": self.config.ucb_discount_category,
                "discount_instance": self.config.ucb_discount_instance,
                "reward_source": self.config.curriculum_score_mode,
                "time_unit": "trainer_round",
            }
            if not isinstance(contract, dict):
                raise ValueError(
                    "discounted UCB checkpoint is missing ducb_contract metadata"
                )
            for key, expected_value in expected.items():
                actual_value = contract.get(key)
                if isinstance(expected_value, float):
                    matches = isinstance(actual_value, (int, float)) and math.isclose(
                        float(actual_value), expected_value, rel_tol=0.0, abs_tol=1e-12
                    )
                else:
                    matches = actual_value == expected_value
                if not matches:
                    raise ValueError(
                        "discounted UCB checkpoint contract mismatch for "
                        f"{key}: expected={expected_value!r}, actual={actual_value!r}"
                    )
        if (
            self.config.sampling_scope == "flat"
            and "category_generation_counts" not in state
        ):
            raise ValueError(
                "flat sampling_scope cannot resume a legacy teacher state "
                "without transactional category_generation_counts; start "
                "fresh or migrate the checkpoint explicitly"
            )
        # A checkpoint is written between trainer rounds.  Never retain an
        # in-flight level/category reservation from a partially completed
        # rollout, including when load() is called on an existing teacher.
        self._pending_score_ids.clear()
        self._pending_replay_ids.clear()
        self._pending_categories.clear()
        self._pending_category_pull_counts.clear()
        self._pending_category_feedback.clear()
        self._selected_batch_categories.clear()
        self._pending_generation_reservations.clear()
        self._selected_replay_score_ages.clear()
        self.iter_count = int(state.get("iter_count", 0))
        self.round_count = int(state.get("round_count", 0))
        self._level_counter = int(state.get("level_counter", 0))
        rng_state = state.get("rng_state")
        if rng_state is not None:
            def _tuple_tree(value: Any) -> Any:
                return tuple(_tuple_tree(v) for v in value) if isinstance(value, list) else value

            self._rng.setstate(_tuple_tree(rng_state))
        else:
            # Old checkpoints did not persist RNG state. Resume deterministically
            # from the configured seed instead of process entropy.
            self._rng.seed(int(state.get("rng_seed", self.config.seed)))
        self.category_staleness = state.get("category_staleness", {})
        self.category_select_counts = state.get("category_select_counts", {})
        self.category_generation_counts = state.get(
            "category_generation_counts", {}
        )
        self.category_ducb_count = {
            str(k): float(v)
            for k, v in state.get("category_ducb_count", {}).items()
        }
        self.category_ducb_reward_sum = {
            str(k): float(v)
            for k, v in state.get("category_ducb_reward_sum", {}).items()
        }
        self.category_ducb_last_round = {
            str(k): int(v)
            for k, v in state.get("category_ducb_last_round", {}).items()
        }
        self.category_learnability_ewma = {
            k: float(v) for k, v in state.get("category_learnability_ewma", {}).items()
        }
        for c in self.categories:
            if c not in self.category_staleness:
                self.category_staleness[c] = 0
            if c not in self.category_select_counts:
                self.category_select_counts[c] = 0
            if c not in self.category_generation_counts:
                self.category_generation_counts[c] = 0
            if c not in self.category_ducb_count:
                self.category_ducb_count[c] = 0.0
            if c not in self.category_ducb_reward_sum:
                self.category_ducb_reward_sum[c] = 0.0
            if c not in self.category_ducb_last_round:
                self.category_ducb_last_round[c] = 0
            if c not in self.category_learnability_ewma:
                self.category_learnability_ewma[c] = 0.0
        self.buffer = {}
        for k, v in state.get("buffer", {}).items():
            diff = v.get("difficulty")
            if diff is None:
                diff = v.get("knobs", {})
            category = resolve_category_slug(self.catalog, v["category"])
            self.buffer[k] = LevelRecord(
                level_id=v["level_id"],
                category=category,
                difficulty=diff,
                ui_path=v.get("ui_path"),
                score=float(v.get("score", 0.0)),
                learnability=float(v.get("learnability", v.get("pos_adv_ewma", v.get("score", 0.0)))),
                reward_latest=float(v.get("reward_latest", v.get("reward_ewma", 0.0))),
                staleness=int(v.get("staleness", v.get("last_seen", 0))),
                last_seen=int(v.get("last_seen", 0)),
                last_scored_round=int(v.get("last_scored_round", 0)),
                n_visits=int(v.get("n_visits", 0)),
                ducb_count=float(v.get("ducb_count", 0.0)),
                ducb_reward_sum=float(v.get("ducb_reward_sum", 0.0)),
                ducb_last_round=int(v.get("ducb_last_round", 0)),
                total_reward=float(v.get("total_reward", 0.0)),
                num_episodes=int(v.get("num_episodes", 0)),
                max_reward=float(v.get("max_reward", 0.0)),
                quality_score=float(v.get("quality_score", 0.0)),
                component_learnability=float(v.get("component_learnability", 0.0)),
                component_latest={
                    str(ck): float(cv)
                    for ck, cv in (v.get("component_latest", {}) or {}).items()
                    if isinstance(cv, (int, float)) and not isinstance(cv, bool)
                },
                parent_id=v.get("parent_id"),
                mutation_type=v.get("mutation_type"),
                chain_depth=int(v.get("chain_depth", 0)),
            )
            # The runtime config is authoritative when intentionally resuming
            # an older max-mode teacher in exact episode-only mode. Default
            # max-mode loads retain their serialized score byte-for-byte.
            if self.config.level_score_mode == "episode":
                self.buffer[k].score = self.buffer[k].learnability
        if self.config.use_ucb and self.config.ucb_variant == "discounted":
            def _validate_mass(
                label: str,
                count: float,
                reward_sum: float,
                last_round: int,
            ) -> None:
                if (
                    not math.isfinite(count)
                    or not math.isfinite(reward_sum)
                    or count < 0.0
                    or reward_sum < 0.0
                    or reward_sum > count + 1e-8
                    or last_round < 0
                    or last_round > self.round_count
                ):
                    raise ValueError(
                        "invalid discounted-UCB checkpoint statistics for "
                        f"{label}: count={count}, reward_sum={reward_sum}, "
                        f"last_round={last_round}, round={self.round_count}"
                    )

            for category in self.categories:
                _validate_mass(
                    f"category:{category}",
                    self.category_ducb_count[category],
                    self.category_ducb_reward_sum[category],
                    self.category_ducb_last_round[category],
                )
            for record in self.buffer.values():
                _validate_mass(
                    f"environment:{record.level_id}",
                    record.ducb_count,
                    record.ducb_reward_sum,
                    record.ducb_last_round,
                )

    # ── Internal: propose branches ──────────────────────────────────

    def _new_level_id(self, category: str) -> str:
        self._level_counter += 1
        return f"lvl_{category}_{self._level_counter:06d}_step{self.iter_count}"

    def _propose_new_in_category(self, category: str) -> dict[str, Any]:
        """Generate a new random env in the given category."""
        difficulty = random_difficulty(self._rng)
        env_id = self._new_level_id(category)
        return {
            "mode": "new",
            "category": category,
            "category_name": self._category_label.get(category, category),
            "difficulty": difficulty,
            "env_id": env_id,
            "ui_structure_path": None,
        }

    def _propose_edit_in_category(self, category: str) -> dict[str, Any]:
        """ACCEL edit: mutate a sparse-gradient frontier parent in-category."""
        # ACCEL must expand a measured learning frontier.  Mutating an
        # unscored preload or an all-fail/all-pass zero-signal level only
        # manufactures more uninformative children and was a major failure
        # mode in the low-signal runs.  New/edit children remain score-only
        # until PLR admits them for replay.
        records = [
            r
            for r in self.buffer.values()
            if (
                r.ui_path is not None
                and r.category == category
                and r.n_visits > 0
                # ACCEL frontier is defined by the sparse episode objective
                # that actually supplies GRPO gradients. Dense component
                # progress may rank diagnostics, but cannot admit a parent
                # whose terminal-reward groups are all identical.
                and r.learnability >= self.config.gradient_support_eps
            )
        ]
        if not records:
            return self._propose_new_in_category(category)

        mutation_type = self._sample_mutation_type()

        ranked = sorted(records, key=lambda r: r.learnability, reverse=True)
        pool = ranked[: max(1, self.config.edit_top_k)]
        if mutation_type != "perturb_difficulty":
            capped = [r for r in pool if r.chain_depth < self.config.max_mutation_chain]
            if capped:
                pool = capped
            else:
                mutation_type = "perturb_difficulty"
        parent = self._rng.choice(pool)

        env_id = self._new_level_id(category)
        base = {
            "mode": "edit",
            "category": category,
            "category_name": self._category_label.get(category, category),
            "env_id": env_id,
            "ui_structure_path": None,
            "parent_id": parent.level_id,
            "parent_ui_path": parent.ui_path,
            "parent_chain_depth": parent.chain_depth,
            "mutation_type": mutation_type,
        }
        if mutation_type == "perturb_difficulty":
            base["difficulty"] = edit_difficulty(
                parent.difficulty,
                n_entries=self.config.edit_n_entries,
                rng=self._rng,
            )
        else:
            base["difficulty"] = dict(parent.difficulty)
        if mutation_type == "compose_multi_app_launcher":
            parent_horizon = int(base["difficulty"].get("max_task_path", 20))
            base["difficulty"]["max_task_path"] = min(30, max(21, parent_horizon + 8))
        if mutation_type == "add_tasks":
            parent_tc = int(parent.difficulty.get("task_count", 4))
            base["n_new"] = self._rng.randint(1, max(1, parent_tc // 2))
        return base

    def _propose_random(self) -> dict[str, Any]:
        """Uniform random new level — used during warmup."""
        category = self._rng.choice(self.categories) if self.categories else "default"
        difficulty = random_difficulty(self._rng)
        env_id = self._new_level_id(category)
        self._update_staleness(category, env_id)
        return {
            "mode": "new",
            "category": category,
            "category_name": self._category_label.get(category, category),
            "difficulty": difficulty,
            "env_id": env_id,
            "ui_structure_path": None,
        }

    def _sample_mutation_type(self) -> str:
        weights = self.config.mutation_weights or {}
        types = list(weights.keys())
        ws = [max(0.0, float(weights[t])) for t in types]
        if not types or sum(ws) <= 0.0:
            return "perturb_difficulty"
        return self._rng.choices(types, weights=ws, k=1)[0]
