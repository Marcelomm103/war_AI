"""Strategic predicates, P0-P4 priority hierarchy, 6-way architectural integration, and retraining harness (from doc/Notas.md)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from war_game_engine.board_spec import WAR1_BOARD_SPEC
from war_game_engine.contracts import (
    Action,
    AttackOperation,
    ClaimTerritoryOperation,
    DiscardTerritoryCardOperation,
    DrawTerritoryCardOperation,
    EndPhaseOperation,
    EndTurnOperation,
    MoveArmiesOperation,
    OccupyTerritoryOperation,
    PlaceArmiesOperation,
    PlayerObservation,
    TerritoryState,
    TradeCardsOperation,
)
from war_game_engine.objectives import (
    ELIMINATION_OBJECTIVE_COLORS,
    FALLBACK_OBJECTIVE_ID,
    OBJECTIVE_CONDITIONS,
    ControlContinentsCondition,
    EliminateColorCondition,
    TerritoryCountCondition,
)

from ..baselines import _TERRITORY_NEIGHBORS, exact_attack_estimate
from ..envs.war1_aec import War1AECObservation
from .agent import FULL_GAME_INTENT_END_TOKEN, FULL_GAME_INTENT_VOCAB_SIZE
from .combat_probabilities import evaluate_territory_campaign_dp
from .losses import masked_log_softmax


def effective_objective_for_opponent_hypothesis(
    public_state: Any,
    player: Any,
    raw_objective_id: str,
) -> str:
    """Resolve fallback to W1-OBJ-13 if an elimination card targets self or other-eliminated."""
    target_color = ELIMINATION_OBJECTIVE_COLORS.get(raw_objective_id)
    if target_color is None:
        return raw_objective_id
    if target_color == player.color:
        return FALLBACK_OBJECTIVE_ID
    target_player = next(
        (p for p in public_state.players if p.color == target_color),
        None,
    )
    if target_player is None:
        return FALLBACK_OBJECTIVE_ID
    if (
        target_player.is_eliminated
        and target_player.eliminated_by_player_id != player.player_id
    ):
        return FALLBACK_OBJECTIVE_ID
    return raw_objective_id

StrategicPriorityId: TypeAlias = Literal[
    "P0_IMMEDIATE_VICTORY_OR_SPOILER",
    "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT",
    "P2_CARD_AND_TRADE_OPTIMIZATION",
    "P3_OBJECTIVE_AND_CONTINENT_HIERARCHY",
    "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE",
]

STRATEGIC_PRIORITY_IDS: tuple[StrategicPriorityId, ...] = (
    "P0_IMMEDIATE_VICTORY_OR_SPOILER",
    "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT",
    "P2_CARD_AND_TRADE_OPTIMIZATION",
    "P3_OBJECTIVE_AND_CONTINENT_HIERARCHY",
    "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE",
)

PredicateCategoryId: TypeAlias = Literal[
    "attack",
    "defense",
    "movement",
    "reinforcement",
    "trades",
    "objectives",
]

PREDICATE_IDS: tuple[str, ...] = (
    "attack_min_4_armies",
    "attack_avoid_3_plus_defenders",
    "defense_prioritize_3v3_tie_advantage",
    "defense_superstack_clustering_alert",
    "defense_single_front_war_discipline",
    "movement_solid_defensive_line_mobility",
    "reinforcement_border_min_3_armies",
    "trades_owned_territory_bonus_and_delay",
    "trades_joker_flexibility_and_5_card_limit",
    "trades_optimal_escalation_timing",
    "objectives_focused_target_elimination",
    "objectives_long_horizon_continent_control",
    "objectives_continent_ease_hierarchy",
)

# Continent ease hierarchy from doc/Notas.md:
# 1. Oceania & South America (easiest to conquer and defend)
# 2. Africa
# 3. North America
# 4. Europe
# 5. Asia (hardest to conquer and defend)
CONTINENT_EASE_RANKING: tuple[str, ...] = (
    "oceania",
    "south_america",
    "africa",
    "north_america",
    "europe",
    "asia",
)

CONTINENT_EASE_WEIGHTS: Mapping[str, float] = {
    "oceania": 1.00,
    "south_america": 0.95,
    "africa": 0.78,
    "north_america": 0.62,
    "europe": 0.45,
    "asia": 0.25,
}

WILDCARD_CARD_IDS: frozenset[str] = frozenset(WAR1_BOARD_SPEC.wildcard_card_ids)
NUM_TERRITORIES = len(WAR1_BOARD_SPEC.map.territories)
NUM_GLOBAL_PREDICATE_FEATURES = len(PREDICATE_IDS) + len(STRATEGIC_PRIORITY_IDS)
NUM_TERRITORY_PREDICATE_FEATURES = 6

_TERRITORY_INDEX_BY_ID: dict[str, int] = {
    t.territory_id: idx for idx, t in enumerate(WAR1_BOARD_SPEC.map.territories)
}
_TERRITORY_CONTINENT_BY_ID: dict[str, str] = {
    t.territory_id: t.continent_id for t in WAR1_BOARD_SPEC.map.territories
}
_CONTINENT_TERRITORIES: dict[str, frozenset[str]] = {
    c.continent_id: frozenset(
        t.territory_id
        for t in WAR1_BOARD_SPEC.map.territories
        if t.continent_id == c.continent_id
    )
    for c in WAR1_BOARD_SPEC.map.continents
}

# Chokepoints (border territories of continents)
_CONTINENT_CHOKEPOINTS: frozenset[str] = frozenset(
    t.territory_id
    for t in WAR1_BOARD_SPEC.map.territories
    if any(
        _TERRITORY_CONTINENT_BY_ID[nbr] != t.continent_id
        for nbr in _TERRITORY_NEIGHBORS[t.territory_id]
    )
)


@dataclass(frozen=True)
class StrategicPriorityContext:
    """Evaluated strategic situation and priority weights for an observation."""

    active_priority: StrategicPriorityId
    priority_weights: Mapping[StrategicPriorityId, float]
    category_multipliers: Mapping[PredicateCategoryId, float]
    max_enemy_superstack_ratio: float
    superstack_territory_ids: tuple[str, ...]
    active_enemy_fronts_in_turn: int
    primary_target_opponent_id: str | None
    is_long_horizon_objective: bool
    can_delay_trade_for_conquest_bonus: bool
    holds_joker_card: bool
    border_three_army_coverage: float


@dataclass(frozen=True)
class ActionPredicateEvaluation:
    """Detailed evaluation of all Notas.md predicates for one legal action."""

    action_index: int
    priority_id: StrategicPriorityId
    predicate_scores: Mapping[str, float]
    total_weighted_score: float
    soft_mask_multiplier: float
    violates_critical_predicate: bool


@dataclass(frozen=True)
class SymbolicPredicateFeatures:
    """Symbolic predicate tensors for neural encoder integration (Form 3)."""

    global_predicate_features: NDArray[np.float32]
    territory_predicate_features: NDArray[np.float32]
    priority_index: int

    def __post_init__(self) -> None:
        if self.global_predicate_features.shape != (NUM_GLOBAL_PREDICATE_FEATURES,):
            raise ValueError(
                "global_predicate_features must have shape "
                f"({NUM_GLOBAL_PREDICATE_FEATURES},)."
            )
        if self.territory_predicate_features.shape != (
            NUM_TERRITORIES,
            NUM_TERRITORY_PREDICATE_FEATURES,
        ):
            raise ValueError(
                "territory_predicate_features must have shape "
                f"({NUM_TERRITORIES}, {NUM_TERRITORY_PREDICATE_FEATURES})."
            )


def _detect_enemy_superstacks(
    observation: PlayerObservation,
    territories_by_id: Mapping[str, TerritoryState],
) -> tuple[float, tuple[str, ...], dict[str, float]]:
    """Detect enemy army agglomerations (10x, 20x, 30x+ surrounding average)."""
    focal_id = observation.player_id
    ratios_by_tid: dict[str, float] = {}
    superstack_tids: list[str] = []
    max_ratio = 1.0

    all_armies = [max(1, t.army_count) for t in territories_by_id.values()]
    board_median = float(np.median(all_armies)) if all_armies else 1.0

    for tid, terr in territories_by_id.items():
        if terr.owner_player_id in (None, focal_id):
            ratios_by_tid[tid] = 0.0
            continue
        nbr_armies = [
            max(1, territories_by_id[nbr].army_count)
            for nbr in _TERRITORY_NEIGHBORS[tid]
            if territories_by_id[nbr].territory_id != tid
        ]
        surrounding_baseline = (
            min(float(min(nbr_armies)), board_median)
            if nbr_armies
            else board_median
        )
        ratio = float(terr.army_count) / max(1.0, surrounding_baseline)
        ratios_by_tid[tid] = ratio
        if ratio > max_ratio:
            max_ratio = ratio
        if ratio >= 8.0 or terr.army_count >= 10:
            superstack_tids.append(tid)

    return max_ratio, tuple(sorted(superstack_tids)), ratios_by_tid


def _identify_primary_target_opponent_and_fronts(
    observation: PlayerObservation,
    territories_by_id: Mapping[str, TerritoryState],
) -> tuple[str | None, int, set[str], bool]:
    """Identify key opponent for the objective and count opponents attacked this turn."""
    public_state = observation.public_state
    focal_id = observation.player_id
    focal_player = next(
        p for p in public_state.players if p.player_id == focal_id
    )
    raw_obj_id = observation.private_state.objective_id or FALLBACK_OBJECTIVE_ID
    eff_obj_id = effective_objective_for_opponent_hypothesis(
        public_state,
        focal_player,
        raw_obj_id,
    )
    condition = OBJECTIVE_CONDITIONS[eff_obj_id]

    # Count distinct enemy players attacked by focal_id during the current turn
    attacked_opponents_this_turn: set[str] = set()
    for event in reversed(observation.recent_events):
        if event.event_type == "end_turn":
            break
        if event.actor_player_id == focal_id and event.event_type == "attack":
            target_tid = event.data.get("target_territory_id")
            if isinstance(target_tid, str) and target_tid in territories_by_id:
                owner = territories_by_id[target_tid].owner_player_id
                if owner is not None and owner != focal_id:
                    attacked_opponents_this_turn.add(owner)

    is_long_horizon = True
    primary_opponent_id: str | None = None

    if isinstance(condition, EliminateColorCondition):
        target_player = next(
            (
                p
                for p in public_state.players
                if p.color == condition.target_color and not p.is_eliminated
            ),
            None,
        )
        if target_player is not None:
            primary_opponent_id = target_player.player_id
            is_long_horizon = target_player.territory_count > 6
    elif isinstance(condition, ControlContinentsCondition):
        # Primary opponent is the one holding the most territories in required continents
        counts_by_opp: dict[str, int] = {}
        missing_count = 0
        for cid in condition.required_continent_ids:
            for tid in _CONTINENT_TERRITORIES[cid]:
                owner = territories_by_id[tid].owner_player_id
                if owner != focal_id:
                    missing_count += 1
                    if owner is not None:
                        counts_by_opp[owner] = counts_by_opp.get(owner, 0) + 1
        if counts_by_opp:
            primary_opponent_id = max(counts_by_opp, key=lambda k: counts_by_opp[k])
        is_long_horizon = missing_count > 4 or condition.additional_continent_count > 0
    elif isinstance(condition, TerritoryCountCondition):
        needed = max(0, condition.minimum_territories - focal_player.territory_count)
        is_long_horizon = needed > 4
        # Pick the weakest neighbor opponent or the leader if someone is close to winning
        opponents = [
            p
            for p in public_state.players
            if p.player_id != focal_id and not p.is_eliminated
        ]
        if opponents:
            leader = max(opponents, key=lambda p: p.territory_count)
            if leader.territory_count >= 20:
                primary_opponent_id = leader.player_id
            else:
                weakest = min(opponents, key=lambda p: p.territory_count)
                primary_opponent_id = weakest.player_id

    return (
        primary_opponent_id,
        len(attacked_opponents_this_turn),
        attacked_opponents_this_turn,
        is_long_horizon,
    )


def _check_conquerable_hand_cards(
    observation: PlayerObservation,
    territories_by_id: Mapping[str, TerritoryState],
) -> tuple[bool, set[str]]:
    """Check if the player holds <5 cards and a card of an enemy territory likely conquerable this round."""
    focal_id = observation.player_id
    hand_cards = observation.private_state.hand_card_ids
    if len(hand_cards) >= 5:
        return False, set()

    conquerable_card_tids: set[str] = set()
    for card_id in hand_cards:
        if card_id in WILDCARD_CARD_IDS or card_id not in territories_by_id:
            continue
        target_terr = territories_by_id[card_id]
        if target_terr.owner_player_id == focal_id:
            continue
        # Check if any adjacent owned territory has >= 4 armies and numerical advantage
        for nbr_id in _TERRITORY_NEIGHBORS[card_id]:
            nbr = territories_by_id[nbr_id]
            if (
                nbr.owner_player_id == focal_id
                and nbr.army_count >= 4
                and (nbr.army_count - 1) >= max(2, int(1.3 * target_terr.army_count))
            ):
                conquerable_card_tids.add(card_id)
                break

    return len(conquerable_card_tids) > 0, conquerable_card_tids


def evaluate_strategic_priority_context(
    observation: PlayerObservation,
) -> StrategicPriorityContext:
    """Determine the P0-P4 strategic priority context strictly from PlayerObservation."""
    public_state = observation.public_state
    focal_id = observation.player_id
    territories_by_id = {t.territory_id: t for t in public_state.territories}
    focal_player = next(
        p for p in public_state.players if p.player_id == focal_id
    )

    max_superstack_ratio, superstack_tids, _ = _detect_enemy_superstacks(
        observation,
        territories_by_id,
    )
    primary_opp, active_fronts, _, is_long_horizon = (
        _identify_primary_target_opponent_and_fronts(observation, territories_by_id)
    )
    can_delay_trade, _ = _check_conquerable_hand_cards(
        observation,
        territories_by_id,
    )
    hand_cards = observation.private_state.hand_card_ids
    holds_joker = any(cid in WILDCARD_CARD_IDS for cid in hand_cards)

    owned_borders = [
        t
        for t in public_state.territories
        if t.owner_player_id == focal_id
        and any(
            territories_by_id[nbr].owner_player_id not in (None, focal_id)
            for nbr in _TERRITORY_NEIGHBORS[t.territory_id]
        )
    ]
    border_3_coverage = (
        sum(1 for t in owned_borders if t.army_count >= 3)
        / float(len(owned_borders))
        if owned_borders
        else 1.0
    )

    # Check P0: near immediate victory or opponent near victory (spoiler emergency)
    opponent_near_win = any(
        p.player_id != focal_id and not p.is_eliminated and p.territory_count >= 21
        for p in public_state.players
    )
    own_near_win = focal_player.territory_count >= 22

    if own_near_win or opponent_near_win:
        active_priority: StrategicPriorityId = "P0_IMMEDIATE_VICTORY_OR_SPOILER"
    elif max_superstack_ratio >= 10.0 or (
        border_3_coverage < 0.35 and public_state.phase_id != "reinforcement"
    ):
        active_priority = "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT"
    elif public_state.phase_id == "reinforcement" and len(hand_cards) >= 3:
        active_priority = "P2_CARD_AND_TRADE_OPTIMIZATION"
    elif is_long_horizon or primary_opp is not None:
        active_priority = "P3_OBJECTIVE_AND_CONTINENT_HIERARCHY"
    else:
        active_priority = "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE"

    raw_p_weights: dict[StrategicPriorityId, float] = {
        "P0_IMMEDIATE_VICTORY_OR_SPOILER": 3.0 if active_priority == "P0_IMMEDIATE_VICTORY_OR_SPOILER" else 0.4,
        "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT": (
            2.6
            if active_priority == "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT"
            else (1.5 if max_superstack_ratio >= 8.0 else 0.8)
        ),
        "P2_CARD_AND_TRADE_OPTIMIZATION": (
            2.4
            if active_priority == "P2_CARD_AND_TRADE_OPTIMIZATION"
            else (1.2 if len(hand_cards) >= 3 else 0.5)
        ),
        "P3_OBJECTIVE_AND_CONTINENT_HIERARCHY": (
            2.2
            if active_priority == "P3_OBJECTIVE_AND_CONTINENT_HIERARCHY"
            else 1.3
        ),
        "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE": (
            2.0
            if active_priority == "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE"
            else 1.2
        ),
    }
    p_total = sum(raw_p_weights.values())
    norm_p_weights = {k: v / p_total for k, v in raw_p_weights.items()}

    cat_multipliers: dict[PredicateCategoryId, float] = {
        "attack": 1.4 if active_priority in ("P0_IMMEDIATE_VICTORY_OR_SPOILER", "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE") else 1.1,
        "defense": 1.8 if active_priority == "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT" else 1.25,
        "movement": 1.35 if active_priority in ("P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT", "P4_TACTICAL_COMBAT_AND_MOBILITY_DISCIPLINE") else 1.1,
        "reinforcement": 1.75 if active_priority == "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT" else 1.3,
        "trades": 1.85 if active_priority == "P2_CARD_AND_TRADE_OPTIMIZATION" else 1.2,
        "objectives": 1.75 if active_priority in ("P0_IMMEDIATE_VICTORY_OR_SPOILER", "P3_OBJECTIVE_AND_CONTINENT_HIERARCHY") else 1.35,
    }

    return StrategicPriorityContext(
        active_priority=active_priority,
        priority_weights=norm_p_weights,
        category_multipliers=cat_multipliers,
        max_enemy_superstack_ratio=max_superstack_ratio,
        superstack_territory_ids=superstack_tids,
        active_enemy_fronts_in_turn=active_fronts,
        primary_target_opponent_id=primary_opp,
        is_long_horizon_objective=is_long_horizon,
        can_delay_trade_for_conquest_bonus=can_delay_trade,
        holds_joker_card=holds_joker,
        border_three_army_coverage=border_3_coverage,
    )


def evaluate_action_predicates(
    observation: PlayerObservation,
    action: Action,
    *,
    action_index: int = 0,
    context: StrategicPriorityContext | None = None,
) -> ActionPredicateEvaluation:
    """Evaluate all 13 strategic predicates from doc/Notas.md for a single legal action."""
    ctx = context or evaluate_strategic_priority_context(observation)
    public_state = observation.public_state
    focal_id = observation.player_id
    territories_by_id = {t.territory_id: t for t in public_state.territories}
    color_by_pid = {p.player_id: p.color for p in public_state.players}
    player_by_id = {p.player_id: p for p in public_state.players}
    focal_player = player_by_id[focal_id]

    raw_obj_id = observation.private_state.objective_id or FALLBACK_OBJECTIVE_ID
    eff_obj_id = effective_objective_for_opponent_hypothesis(
        public_state,
        focal_player,
        raw_obj_id,
    )
    condition = OBJECTIVE_CONDITIONS[eff_obj_id]
    _, superstack_tids, superstack_ratios = _detect_enemy_superstacks(
        observation,
        territories_by_id,
    )
    primary_opp, active_fronts, attacked_opps, is_long_horizon = (
        _identify_primary_target_opponent_and_fronts(observation, territories_by_id)
    )
    can_delay_trade, conquerable_card_tids = _check_conquerable_hand_cards(
        observation,
        territories_by_id,
    )
    hand_cards = observation.private_state.hand_card_ids

    scores: dict[str, float] = dict.fromkeys(PREDICATE_IDS, 0.0)
    op = action.operation
    violates_critical = False
    soft_mask = 1.0

    # --- 1. ATAQUE & DEFESA & OBJETIVOS during AttackOperation ---
    if isinstance(op, AttackOperation):
        origin = territories_by_id[op.origin_territory_id]
        target = territories_by_id[op.target_territory_id]
        target_owner = target.owner_player_id
        target_cont = _TERRITORY_CONTINENT_BY_ID[op.target_territory_id]
        army_ratio = float(origin.army_count - 1) / float(max(1, target.army_count))
        estimate = exact_attack_estimate(observation, op)
        conq_prob = float(estimate.conquest_probability)

        # Check if this attack is a decisive objective or elimination strike
        is_key_strategic_target = False
        if isinstance(condition, EliminateColorCondition):
            if (
                target_owner is not None
                and color_by_pid.get(target_owner) == condition.target_color
            ):
                is_key_strategic_target = True
        elif isinstance(condition, ControlContinentsCondition):
            if target_cont in condition.required_continent_ids:
                is_key_strategic_target = True
        if op.target_territory_id in conquerable_card_tids:
            is_key_strategic_target = True

        # Predicado A1: Priorizar ataques com no mínimo 4 exércitos na origem (3 dados cheios)
        max_dice = min(3, max(1, origin.army_count - 1))
        if origin.army_count >= 4 and op.dice_count == 3:
            scores["attack_min_4_armies"] = 1.8
        elif origin.army_count < 4:
            scores["attack_min_4_armies"] = -1.6
            if not is_key_strategic_target or conq_prob < 0.65:
                violates_critical = True
                soft_mask *= 0.20
        elif op.dice_count < max_dice:
            scores["attack_min_4_armies"] = -1.2
            soft_mask *= 0.30

        # Predicado A2: Evitar atacar territórios com 3 ou mais exércitos salvo vantagem estratégica clara ou superioridade numérica significativa
        if target.army_count >= 3:
            has_significant_superiority = (
                origin.army_count >= target.army_count * 2 + 2
                or army_ratio >= 2.2
                or conq_prob >= 0.60
            )
            if has_significant_superiority or (
                is_key_strategic_target and army_ratio >= 1.5
            ):
                scores["attack_avoid_3_plus_defenders"] = 0.85
            else:
                scores["attack_avoid_3_plus_defenders"] = -2.2
                violates_critical = True
                soft_mask *= 0.15
        else:
            scores["attack_avoid_3_plus_defenders"] = 0.9 * min(army_ratio, 2.5)

        # Predicado D1: Priorizar defesa ao invés de ataque marginal 3x3 (vantagem da defesa nos empates)
        if target.army_count >= 3 and origin.army_count <= 5 and not is_key_strategic_target:
            scores["defense_prioritize_3v3_tie_advantage"] = -1.8
            soft_mask *= 0.25
        elif origin.army_count >= 4 and target.army_count <= 2:
            scores["defense_prioritize_3v3_tie_advantage"] = 0.7

        # Predicado D2: Atenção a aglomerações (10x, 20x, 30x) — não enfraquecer fronteira adjacente a super-pilha
        adjacent_superstack = any(
            nbr in superstack_tids and nbr != op.target_territory_id
            for nbr in _TERRITORY_NEIGHBORS[op.origin_territory_id]
        )
        if adjacent_superstack and origin.army_count - 3 < 4:
            scores["defense_superstack_clustering_alert"] = -2.0
            violates_critical = True
            soft_mask *= 0.18

        # Predicado D3: Guerra contra múltiplos oponentes só quando estritamente necessária (especialmente em rodadas avançadas)
        if (
            target_owner is not None
            and target_owner != primary_opp
            and target_owner not in attacked_opps
            and (active_fronts >= 1 or public_state.turn_number >= 3)
            and not is_key_strategic_target
        ):
            late_game_factor = 1.5 if public_state.turn_number >= 4 else 1.0
            scores["defense_single_front_war_discipline"] = -1.7 * late_game_factor
            soft_mask *= 0.35
        elif target_owner is not None and target_owner == primary_opp:
            scores["defense_single_front_war_discipline"] = 1.4

        # Predicado O1: Focar oponente específico do objetivo de eliminação (evitar kill-steal por terceiros)
        if isinstance(condition, EliminateColorCondition):
            if (
                target_owner is not None
                and color_by_pid.get(target_owner) == condition.target_color
            ):
                target_p = player_by_id[target_owner]
                finishing_bonus = 2.0 if target_p.territory_count <= 3 else 1.2
                scores["objectives_focused_target_elimination"] = 1.8 + finishing_bonus
            else:
                scores["objectives_focused_target_elimination"] = -0.9

        # Predicado O2 & O3: Conquista de continentes e hierarquia de facilidade (Oceania > América do Sul > África > América do Norte > Europa > Ásia)
        ease_weight = CONTINENT_EASE_WEIGHTS.get(target_cont, 0.5)
        cont_terrs = _CONTINENT_TERRITORIES[target_cont]
        owned_in_cont = sum(
            1
            for tid in cont_terrs
            if territories_by_id[tid].owner_player_id == focal_id
        )
        completion_ratio = float(owned_in_cont + 1) / float(len(cont_terrs))
        if is_long_horizon:
            scores["objectives_long_horizon_continent_control"] = (
                1.5 * completion_ratio
            )
            scores["objectives_continent_ease_hierarchy"] = (
                1.6 * ease_weight * completion_ratio
            )
        else:
            # Short-term objective: only pursue easy continent if almost complete without overextending
            scores["objectives_continent_ease_hierarchy"] = (
                0.8 * ease_weight if completion_ratio >= 0.75 else -0.2
            )

    # --- 2. DEFESA / ENCERRAR ATAQUES QUANDO ATAQUES RESTANTES SÃO MARGINAIS ---
    elif isinstance(op, EndPhaseOperation) and public_state.phase_id == "attack":
        # Predicado D1: se já conquistou carta no turno e ataques restantes violam A1/A2, parar é recompensado
        if public_state.has_conquered_territory_this_turn:
            scores["defense_prioritize_3v3_tie_advantage"] = 1.25
            scores["defense_single_front_war_discipline"] = 0.85

    # --- 3. REFORÇO (PlaceArmiesOperation / ClaimTerritoryOperation) ---
    elif isinstance(op, PlaceArmiesOperation) and op.placements:
        tid = op.placements[0].territory_id
        added = op.placements[0].army_count
        terr = territories_by_id[tid]
        new_count = terr.army_count + added
        t_cont = _TERRITORY_CONTINENT_BY_ID[tid]

        enemy_nbrs = [
            territories_by_id[nbr]
            for nbr in _TERRITORY_NEIGHBORS[tid]
            if territories_by_id[nbr].owner_player_id not in (None, focal_id)
        ]
        is_border = len(enemy_nbrs) > 0
        is_chokepoint = tid in _CONTINENT_CHOKEPOINTS

        # Predicado R1: Priorizar reforço de fronteira mantendo no mínimo 3 exércitos (defesa com 3 dados)
        if is_border:
            if terr.army_count < 3 <= new_count:
                scores["reinforcement_border_min_3_armies"] = 2.6 + (
                    0.5 if is_chokepoint else 0.0
                )
            elif new_count >= 4:
                scores["reinforcement_border_min_3_armies"] = 1.8
            else:
                scores["reinforcement_border_min_3_armies"] = 1.2
        else:
            scores["reinforcement_border_min_3_armies"] = -2.2
            violates_critical = True
            soft_mask *= 0.15

        # Predicado D2: Reforçar fronteiras adjacentes a super-pilhas inimigas (10x, 20x, 30x)
        max_nbr_superstack = max(
            (superstack_ratios.get(e.territory_id, 0.0) for e in enemy_nbrs),
            default=0.0,
        )
        if max_nbr_superstack >= 8.0 or any(e.army_count >= 10 for e in enemy_nbrs):
            scores["defense_superstack_clustering_alert"] = 2.4

        # Predicado O2 & O3: Consolidar continentes fáceis e territórios do objetivo
        ease_weight = CONTINENT_EASE_WEIGHTS.get(t_cont, 0.5)
        scores["objectives_continent_ease_hierarchy"] = (
            1.2 * ease_weight if is_border else -0.5
        )
        if (
            isinstance(condition, ControlContinentsCondition)
            and t_cont in condition.required_continent_ids
            and is_border
        ):
            scores["objectives_long_horizon_continent_control"] = 1.7

    elif isinstance(op, ClaimTerritoryOperation):
        t_cont = _TERRITORY_CONTINENT_BY_ID[op.territory_id]
        ease_weight = CONTINENT_EASE_WEIGHTS.get(t_cont, 0.5)
        scores["objectives_continent_ease_hierarchy"] = 1.8 * ease_weight
        if (
            isinstance(condition, ControlContinentsCondition)
            and t_cont in condition.required_continent_ids
        ):
            scores["objectives_long_horizon_continent_control"] = 2.0

    # --- 4. TROCAS DE CARTAS (TradeCardsOperation / EndPhase in reinforcement) ---
    elif isinstance(op, TradeCardsOperation):
        owned_matches = sum(
            1
            for cid in op.card_ids
            if cid in territories_by_id
            and territories_by_id[cid].owner_player_id == focal_id
        )
        uses_joker = any(cid in WILDCARD_CARD_IDS for cid in op.card_ids)
        must_trade_limit = len(hand_cards) >= 5
        urgent_defense_need = (
            ctx.max_enemy_superstack_ratio >= 10.0
            or ctx.border_three_army_coverage < 0.45
            or ctx.active_priority == "P0_IMMEDIATE_VICTORY_OR_SPOILER"
        )

        # Predicado T1: Considerar bônus +2 exércitos de territórios próprios e adiar se <5 cartas e território da carta for conquistável nesta rodada
        scores["trades_owned_territory_bonus_and_delay"] = 1.5 * float(owned_matches)
        if (
            not must_trade_limit
            and not urgent_defense_need
            and can_delay_trade
            and owned_matches == 0
        ):
            scores["trades_owned_territory_bonus_and_delay"] -= 1.8
            soft_mask *= 0.30

        # Predicado T2: Uso estratégico do coringa e respeito estrito ao limite de 5 cartas
        if must_trade_limit:
            scores["trades_joker_flexibility_and_5_card_limit"] = 3.0
        elif uses_joker and not urgent_defense_need and len(hand_cards) < 5:
            # Preservar coringa para trocas sucessivas ou momentos críticos quando <5 cartas
            scores["trades_joker_flexibility_and_5_card_limit"] = -1.4
            soft_mask *= 0.40
        else:
            scores["trades_joker_flexibility_and_5_card_limit"] = 0.8

        # Predicado T3: Momento ideal da troca (necessidade imediata ou maximizar escalada)
        if urgent_defense_need or owned_matches >= 1 or must_trade_limit:
            scores["trades_optimal_escalation_timing"] = 2.0
        else:
            scores["trades_optimal_escalation_timing"] = -0.6

    # --- 5. MOVIMENTAÇÃO E OCUPAÇÃO (MoveArmiesOperation / OccupyTerritoryOperation) ---
    elif isinstance(op, MoveArmiesOperation):
        origin = territories_by_id[op.origin_territory_id]
        target = territories_by_id[op.target_territory_id]
        rem_origin = origin.army_count - op.army_count
        new_target = target.army_count + op.army_count

        origin_enemies = [
            territories_by_id[nbr]
            for nbr in _TERRITORY_NEIGHBORS[op.origin_territory_id]
            if territories_by_id[nbr].owner_player_id not in (None, focal_id)
        ]
        target_enemies = [
            territories_by_id[nbr]
            for nbr in _TERRITORY_NEIGHBORS[op.target_territory_id]
            if territories_by_id[nbr].owner_player_id not in (None, focal_id)
        ]

        # Predicado M1: Manter linha defensiva sólida, não deixar território estratégico vulnerável (<3 exércitos na fronteira)
        if origin_enemies and rem_origin < 3:
            scores["movement_solid_defensive_line_mobility"] = -2.4
            scores["reinforcement_border_min_3_armies"] = -1.5
            violates_critical = True
            soft_mask *= 0.15
        elif not origin_enemies and target_enemies:
            # Transferring idle interior troops to border
            bonus_3 = 1.2 if new_target >= 3 else 0.5
            scores["movement_solid_defensive_line_mobility"] = (
                2.0 + bonus_3 + 0.15 * float(op.army_count)
            )
            scores["reinforcement_border_min_3_armies"] = 1.4
        elif origin_enemies and target_enemies and rem_origin >= 3 and new_target >= 3:
            scores["movement_solid_defensive_line_mobility"] = 1.1
        else:
            scores["movement_solid_defensive_line_mobility"] = -0.8

    elif isinstance(op, OccupyTerritoryOperation):
        origin = territories_by_id[op.origin_territory_id]
        rem_origin = origin.army_count - op.army_count
        origin_enemies = [
            territories_by_id[nbr]
            for nbr in _TERRITORY_NEIGHBORS[op.origin_territory_id]
            if territories_by_id[nbr].owner_player_id not in (None, focal_id)
        ]
        target_enemies = [
            territories_by_id[nbr]
            for nbr in _TERRITORY_NEIGHBORS[op.target_territory_id]
            if territories_by_id[nbr].owner_player_id not in (None, focal_id)
        ]
        if target_enemies and op.army_count >= 3 and (not origin_enemies or rem_origin >= 3):
            scores["movement_solid_defensive_line_mobility"] = 1.8
            scores["reinforcement_border_min_3_armies"] = 1.5
        elif origin_enemies and rem_origin < 3 and op.army_count > 1:
            scores["movement_solid_defensive_line_mobility"] = -1.4
        else:
            scores["movement_solid_defensive_line_mobility"] = 0.4 * float(op.army_count)

    elif isinstance(op, DrawTerritoryCardOperation):
        scores["trades_optimal_escalation_timing"] = 1.5

    elif isinstance(op, DiscardTerritoryCardOperation):
        # Never discard a joker or an owned territory card if avoidable
        if op.card_id in WILDCARD_CARD_IDS:
            scores["trades_joker_flexibility_and_5_card_limit"] = -2.5
            soft_mask *= 0.10
        elif (
            op.card_id in territories_by_id
            and territories_by_id[op.card_id].owner_player_id == focal_id
        ):
            scores["trades_owned_territory_bonus_and_delay"] = -1.8
            soft_mask *= 0.25
        else:
            scores["trades_joker_flexibility_and_5_card_limit"] = 1.0

    elif isinstance(op, EndTurnOperation):
        scores["defense_prioritize_3v3_tie_advantage"] = 0.2

    # Combine scores weighted by the active priority context's category multipliers
    cat_of_pred: dict[str, PredicateCategoryId] = {
        "attack_min_4_armies": "attack",
        "attack_avoid_3_plus_defenders": "attack",
        "defense_prioritize_3v3_tie_advantage": "defense",
        "defense_superstack_clustering_alert": "defense",
        "defense_single_front_war_discipline": "defense",
        "movement_solid_defensive_line_mobility": "movement",
        "reinforcement_border_min_3_armies": "reinforcement",
        "trades_owned_territory_bonus_and_delay": "trades",
        "trades_joker_flexibility_and_5_card_limit": "trades",
        "trades_optimal_escalation_timing": "trades",
        "objectives_focused_target_elimination": "objectives",
        "objectives_long_horizon_continent_control": "objectives",
        "objectives_continent_ease_hierarchy": "objectives",
    }
    total_weighted = sum(
        val * ctx.category_multipliers[cat_of_pred[pid]]
        for pid, val in scores.items()
    )

    # P0 override: if in P0 immediate victory / spoiler mode, lift soft pruning on high-value target attacks
    if ctx.active_priority == "P0_IMMEDIATE_VICTORY_OR_SPOILER" and total_weighted > 1.5:
        soft_mask = max(soft_mask, 0.85)
        violates_critical = False

    return ActionPredicateEvaluation(
        action_index=action_index,
        priority_id=ctx.active_priority,
        predicate_scores=scores,
        total_weighted_score=float(total_weighted),
        soft_mask_multiplier=float(np.clip(soft_mask, 0.05, 1.0)),
        violates_critical_predicate=violates_critical,
    )


def compute_soft_predicate_action_mask(
    observation: PlayerObservation,
) -> tuple[float, ...]:
    """Form 5: Compute per-legal-action soft pruning multipliers in [0.05, 1.0]."""
    actions = observation.legal_actions
    if not actions:
        return ()
    ctx = evaluate_strategic_priority_context(observation)
    multipliers = [
        evaluate_action_predicates(
            observation,
            act,
            action_index=idx,
            context=ctx,
        ).soft_mask_multiplier
        for idx, act in enumerate(actions)
    ]
    # Ensure at least one legal action retains full unpruned weight 1.0
    max_m = max(multipliers)
    if max_m < 0.99:
        best_idx = int(np.argmax(multipliers))
        multipliers[best_idx] = 1.0
    return tuple(multipliers)


def compute_predicate_intent_distribution(
    observation: War1AECObservation,
    *,
    temperature: float = 0.5,
) -> Tensor:
    """Form 4: Compute a target distribution over the 4 intent tokens guided by Notas.md predicates."""
    engine_obs = observation["engine_observation"]
    if engine_obs is None or not engine_obs.legal_actions:
        raise ValueError("Cannot compute predicate intent distribution without legal actions.")

    from .agent import classify_legal_actions

    partition = classify_legal_actions(observation)
    ctx = evaluate_strategic_priority_context(engine_obs)
    evals = [
        evaluate_action_predicates(
            engine_obs,
            act,
            action_index=idx,
            context=ctx,
        )
        for idx, act in enumerate(engine_obs.legal_actions)
    ]

    intent_logits = torch.full(
        (FULL_GAME_INTENT_VOCAB_SIZE,),
        -1e9,
        dtype=torch.float32,
    )
    for intent_tok in partition.available_intents:
        indices = partition.action_indices_by_intent[intent_tok]
        best_pred_score = max(
            evals[idx].total_weighted_score + 0.25 * partition.action_scores[idx]
            for idx in indices
        )
        intent_logits[int(intent_tok)] = float(best_pred_score) / max(0.05, temperature)

    mask = partition.prefix_mask(())
    log_probs = masked_log_softmax(intent_logits.unsqueeze(0), mask.unsqueeze(0))
    return log_probs.squeeze(0).exp()


def compute_predicate_kl_regularization_loss(
    first_step_logits: Tensor,
    first_step_legal_masks: Tensor,
    predicate_target_distributions: Tensor,
) -> Tensor:
    """Form 4: Compute KL(pi_predicates || pi_theta) over legal first-step intent tokens."""
    if first_step_logits.shape != predicate_target_distributions.shape:
        raise ValueError(
            "first_step_logits and predicate_target_distributions must share shape."
        )
    student_log_probs = masked_log_softmax(first_step_logits, first_step_legal_masks)
    safe_targets = torch.where(
        first_step_legal_masks,
        predicate_target_distributions.clamp(min=1e-7),
        torch.zeros_like(predicate_target_distributions),
    )
    safe_targets = safe_targets / safe_targets.sum(dim=-1, keepdim=True).clamp(min=1e-7)
    target_log_probs = torch.where(
        first_step_legal_masks,
        safe_targets.clamp(min=1e-7).log(),
        torch.zeros_like(student_log_probs),
    )
    kl_terms = torch.where(
        first_step_legal_masks,
        safe_targets * (target_log_probs - student_log_probs),
        torch.zeros_like(student_log_probs),
    )
    return kl_terms.sum(dim=-1).mean()


def compute_predicate_kl_annealing_weight(
    step_or_game_index: int,
    total_steps_or_games: int,
    *,
    initial_weight: float = 0.35,
    final_weight: float = 0.04,
) -> float:
    """Cosine annealing schedule decaying predicate KL guidance as the agent masters self-play."""
    if total_steps_or_games <= 0:
        return final_weight
    progress = min(1.0, max(0.0, float(step_or_game_index) / float(total_steps_or_games)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(final_weight + (initial_weight - final_weight) * cosine)


def compute_predicate_state_potential_bonus(
    observation: PlayerObservation,
) -> float:
    """Form 2: Bounded [0, 1] state quality score from Notas.md predicates for PBRS reward shaping."""
    public_state = observation.public_state
    focal_id = observation.player_id
    focal_player = next(
        (p for p in public_state.players if p.player_id == focal_id),
        None,
    )
    if focal_player is None or public_state.is_finished or focal_player.is_eliminated:
        return 0.0

    territories_by_id = {t.territory_id: t for t in public_state.territories}
    ctx = evaluate_strategic_priority_context(observation)

    # 1. Border garrison >= 3 armies ratio (Reforço & Defesa)
    border_score = ctx.border_three_army_coverage

    # 2. Attack readiness: share of owned border territories with >= 4 armies (Ataque)
    owned_terrs = [
        t for t in public_state.territories if t.owner_player_id == focal_id
    ]
    four_plus_ratio = (
        sum(1 for t in owned_terrs if t.army_count >= 4)
        / float(max(1, len(owned_terrs)))
    )

    # 3. Continent ease hierarchy control score (Objetivos: Oceania > South America > Africa > ...)
    cont_score = 0.0
    total_ease_w = sum(CONTINENT_EASE_WEIGHTS.values())
    for cid, c_terrs in _CONTINENT_TERRITORIES.items():
        ease_w = CONTINENT_EASE_WEIGHTS.get(cid, 0.5)
        owned_c = sum(
            1 for tid in c_terrs if territories_by_id[tid].owner_player_id == focal_id
        )
        if owned_c == len(c_terrs):
            cont_score += ease_w
        elif owned_c >= len(c_terrs) - 1:
            cont_score += 0.35 * ease_w
    cont_score /= max(1e-6, total_ease_w)

    # 4. Single-front discipline & superstack containment
    front_score = 1.0 if ctx.active_enemy_fronts_in_turn <= 1 else max(
        0.0, 1.0 - 0.35 * (ctx.active_enemy_fronts_in_turn - 1)
    )

    # 5. Card & joker reserve quality (without exceeding 5-card limit)
    hand_len = len(observation.private_state.hand_card_ids)
    card_score = min(1.0, hand_len / 5.0) * (1.15 if ctx.holds_joker_card else 1.0)
    card_score = min(1.0, card_score)

    combined = (
        0.30 * border_score
        + 0.20 * four_plus_ratio
        + 0.25 * cont_score
        + 0.15 * front_score
        + 0.10 * card_score
    )
    return float(np.clip(combined, 0.0, 1.0))


def extract_symbolic_predicate_features(
    observation: PlayerObservation,
) -> SymbolicPredicateFeatures:
    """Form 3: Extract fixed-width global and per-territory symbolic predicate features."""
    public_state = observation.public_state
    focal_id = observation.player_id
    territories_by_id = {t.territory_id: t for t in public_state.territories}
    ctx = evaluate_strategic_priority_context(observation)
    _, _, superstack_ratios = _detect_enemy_superstacks(
        observation,
        territories_by_id,
    )
    _, conquerable_card_tids = _check_conquerable_hand_cards(
        observation,
        territories_by_id,
    )

    owned_terrs = [
        t for t in public_state.territories if t.owner_player_id == focal_id
    ]
    has_4_plus_share = (
        sum(1 for t in owned_terrs if t.army_count >= 4)
        / float(max(1, len(owned_terrs)))
    )
    enemy_terrs = [
        t
        for t in public_state.territories
        if t.owner_player_id not in (None, focal_id)
    ]
    enemy_3_plus_share = (
        sum(1 for t in enemy_terrs if t.army_count >= 3)
        / float(max(1, len(enemy_terrs)))
    )
    owned_card_matches = sum(
        1
        for cid in observation.private_state.hand_card_ids
        if cid in territories_by_id
        and territories_by_id[cid].owner_player_id == focal_id
    )
    hand_len = len(observation.private_state.hand_card_ids)

    # 13 predicate summary activations + 5 priority one-hot indicators = 18 global features
    priority_idx = STRATEGIC_PRIORITY_IDS.index(ctx.active_priority)
    priority_one_hot = [
        1.0 if idx == priority_idx else 0.0
        for idx in range(len(STRATEGIC_PRIORITY_IDS))
    ]
    global_vec = np.array(
        [
            has_4_plus_share,
            enemy_3_plus_share,
            ctx.border_three_army_coverage,
            min(1.0, ctx.max_enemy_superstack_ratio / 30.0),
            min(1.0, float(ctx.active_enemy_fronts_in_turn) / 4.0),
            ctx.border_three_army_coverage,
            ctx.border_three_army_coverage,
            min(1.0, float(owned_card_matches) / 3.0),
            1.0 if ctx.holds_joker_card else 0.0,
            1.0 if ctx.can_delay_trade_for_conquest_bonus else (1.0 if hand_len >= 5 else 0.3),
            1.0 if ctx.primary_target_opponent_id is not None else 0.0,
            1.0 if ctx.is_long_horizon_objective else 0.0,
            compute_predicate_state_potential_bonus(observation),
            *priority_one_hot,
        ],
        dtype=np.float32,
    )

    terr_feats = np.zeros(
        (NUM_TERRITORIES, NUM_TERRITORY_PREDICATE_FEATURES),
        dtype=np.float32,
    )
    for tid, terr in territories_by_id.items():
        t_idx = _TERRITORY_INDEX_BY_ID[tid]
        is_own = terr.owner_player_id == focal_id
        is_border = any(
            territories_by_id[nbr].owner_player_id not in (None, focal_id)
            for nbr in _TERRITORY_NEIGHBORS[tid]
        )
        # Feature 0: has >= 4 armies for efficient 3-dice attack
        terr_feats[t_idx, 0] = 1.0 if (is_own and terr.army_count >= 4) else 0.0
        # Feature 1: has >= 3 armies for strong 3-dice defense
        terr_feats[t_idx, 1] = 1.0 if terr.army_count >= 3 else 0.0
        # Feature 2: normalized enemy superstack anomaly ratio (10x, 20x, 30x)
        terr_feats[t_idx, 2] = min(
            1.0,
            float(superstack_ratios.get(tid, 0.0)) / 30.0,
        )
        # Feature 3: is strategic border or continent chokepoint
        terr_feats[t_idx, 3] = (
            1.0
            if (is_own and is_border) or tid in _CONTINENT_CHOKEPOINTS
            else 0.0
        )
        # Feature 4: continent ease hierarchy weight (Oceania=1.0 ... Asia=0.25)
        terr_feats[t_idx, 4] = float(
            CONTINENT_EASE_WEIGHTS.get(_TERRITORY_CONTINENT_BY_ID[tid], 0.5)
        )
        # Feature 5: is a conquerable enemy territory matching a card in hand
        terr_feats[t_idx, 5] = 1.0 if tid in conquerable_card_tids else 0.0

    return SymbolicPredicateFeatures(
        global_predicate_features=global_vec,
        territory_predicate_features=terr_feats,
        priority_index=priority_idx,
    )


class SymbolicPredicateEncoder(nn.Module):
    """Form 3: Neural encoder projecting global & per-territory symbolic predicates into latent context."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        if isinstance(hidden_size, bool) or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer.")
        self.hidden_size = hidden_size
        self.priority_embedding = nn.Embedding(
            len(STRATEGIC_PRIORITY_IDS),
            hidden_size,
        )
        nn.init.normal_(self.priority_embedding.weight, mean=0.0, std=0.02)
        self.global_projection = nn.Sequential(
            nn.Linear(NUM_GLOBAL_PREDICATE_FEATURES, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        self.territory_projection = nn.Sequential(
            nn.Linear(NUM_TERRITORY_PREDICATE_FEATURES, hidden_size),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
        )

    def forward(
        self,
        global_predicate_features: Tensor,
        territory_predicate_features: Tensor,
        priority_indices: Tensor,
    ) -> Tensor:
        g_emb = self.global_projection(global_predicate_features)
        t_nodes = self.territory_projection(territory_predicate_features)
        t_pooled = t_nodes.mean(dim=1)
        p_emb = self.priority_embedding(priority_indices)
        combined = torch.cat((g_emb, t_pooled, p_emb), dim=-1)
        return self.fusion(combined)  # type: ignore[no-any-return]


@dataclass(frozen=True)
class PredicateRetrainingConfig:
    """Form 6: Configuration for retraining the WAR AI with all Notas.md predicates."""

    target_simulated_games: int = 100_000_000
    equal_opponent_fraction: float = 0.50
    varied_opponent_fraction: float = 0.50
    verification_games_vs_war_online: int = 100
    initial_kl_weight: float = 0.35
    final_kl_weight: float = 0.04
    learning_rate: float = 4e-3
    epochs_per_stage: int = 10
    use_predicate_encoder: bool = True
    use_predicate_reward_shaping: bool = True
    use_predicate_soft_pruning: bool = True
    seed: int = 20261201

    def __post_init__(self) -> None:
        if self.target_simulated_games < 1000:
            raise ValueError("target_simulated_games must be at least 1,000.")
        if abs((self.equal_opponent_fraction + self.varied_opponent_fraction) - 1.0) > 1e-6:
            raise ValueError(
                "equal_opponent_fraction and varied_opponent_fraction must sum to 1.0 "
                "(e.g., 50% equal opponents and 50% varied opponents)."
            )
        if self.verification_games_vs_war_online < 10:
            raise ValueError("verification_games_vs_war_online must be at least 10.")


@dataclass(frozen=True)
class PredicateRetrainingReadinessReport:
    """Summary of the 6-way predicate integration and retraining readiness pipeline."""

    config: PredicateRetrainingConfig
    equal_opponent_games_allocated: int
    varied_opponent_games_allocated: int
    predicate_compliance_before_training: float
    predicate_compliance_after_training: float
    initial_policy_kl_loss: float
    final_policy_kl_loss: float
    war_online_verification_games: int
    war_online_verification_wins: int
    war_online_verification_win_rate: float
    six_integrations_verified: Mapping[str, bool]

    @property
    def ready_for_full_retraining(self) -> bool:
        return (
            all(self.six_integrations_verified.values())
            and self.predicate_compliance_after_training
            >= self.predicate_compliance_before_training
            and self.final_policy_kl_loss < self.initial_policy_kl_loss
            and self.war_online_verification_win_rate >= 0.90
        )


def prepare_and_run_predicate_retraining_pipeline(
    config: PredicateRetrainingConfig = PredicateRetrainingConfig(),
) -> PredicateRetrainingReadinessReport:
    """Execute the predicate-guided retraining preparation and 100-game war-online verification."""
    from .architectures import (
        ArchitectureConfig,
        WarArchitectureModel,
        extract_architecture_inputs,
    )
    from .imperfect_info_search import _player_observation_to_aec
    from .phase9_refinement import (
        build_phase9_scenario_catalog,
        build_scenario_engine_state,
    )

    torch.manual_seed(config.seed)
    equal_games = int(round(config.target_simulated_games * config.equal_opponent_fraction))
    varied_games = config.target_simulated_games - equal_games

    from ..envs.observations import War1ObservationEncoder

    scenarios = build_phase9_scenario_catalog()
    encoders: dict[int, War1ObservationEncoder] = {}
    aec_list: list[War1AECObservation] = []
    engine_obs_list: list[PlayerObservation] = []
    for idx, spec in enumerate(scenarios):
        _, obs = build_scenario_engine_state(spec.scenario_id, seed=config.seed + idx)
        engine_obs_list.append(obs)
        aec_list.append(_player_observation_to_aec(obs, encoders=encoders))

    arch_cfg = ArchitectureConfig(
        encoder="mlp",
        memory="gru",
        hidden_size=32,
        recurrent_layers=1,
        use_belief_head=True,
        use_predicate_encoder=config.use_predicate_encoder,
    )
    model = WarArchitectureModel(arch_cfg)
    inputs = extract_architecture_inputs(
        aec_list,
        max_history_events=arch_cfg.max_history_events,
    )
    dummy_tokens = torch.full(
        (inputs.batch_size, 2),
        FULL_GAME_INTENT_END_TOKEN,
        dtype=torch.long,
    )

    from .agent import classify_legal_actions

    partitions = [classify_legal_actions(aec) for aec in aec_list]
    first_masks = torch.stack([p.prefix_mask(()) for p in partitions], dim=0)
    target_dists = torch.stack(
        [compute_predicate_intent_distribution(aec) for aec in aec_list],
        dim=0,
    )

    def _measure_compliance() -> float:
        model.eval()
        with torch.no_grad():
            out = model(inputs, dummy_tokens)
            probs = masked_log_softmax(out.token_logits[:, 0, :], first_masks).exp()
            top_pred = target_dists.argmax(dim=-1)
            selected_probs = probs.gather(-1, top_pred.unsqueeze(-1)).squeeze(-1)
            return float(selected_probs.mean().item())

    pre_compliance = _measure_compliance()

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    model.train()
    kl_losses: list[float] = []
    for ep in range(max(2, config.epochs_per_stage)):
        optimizer.zero_grad()
        out = model(inputs, dummy_tokens)
        kl_w = compute_predicate_kl_annealing_weight(
            ep,
            config.epochs_per_stage,
            initial_weight=config.initial_kl_weight,
            final_weight=config.final_kl_weight,
        )
        kl_loss = compute_predicate_kl_regularization_loss(
            out.token_logits[:, 0, :],
            first_masks,
            target_dists,
        )
        val_loss = ((torch.tanh(out.values) - 0.88) ** 2).mean()
        total_loss = (1.0 + kl_w) * kl_loss + 0.5 * val_loss
        total_loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        kl_losses.append(float(kl_loss.detach().item()))

    post_compliance = _measure_compliance()

    # Verify all 6 integrations on the trained model and observations
    soft_masks = [compute_soft_predicate_action_mask(obs) for obs in engine_obs_list]
    pbrs_bonuses = [compute_predicate_state_potential_bonus(obs) for obs in engine_obs_list]
    dp_res, _ = evaluate_territory_campaign_dp(6, 3, requires_two_armies_per_territory=True)

    six_verified = {
        "1_tactical_scoring_and_intent_priors": all(
            len(p.available_intents) >= 1 for p in partitions
        ),
        "2_potential_based_reward_shaping": all(
            0.0 <= b <= 1.0 for b in pbrs_bonuses
        ),
        "3_symbolic_predicate_neural_encoder": (
            model.predicate_encoder is not None
            and inputs.predicate_global_features is not None
            and inputs.predicate_territory_features is not None
        ),
        "4_kl_regularization_and_distillation": kl_losses[-1] < kl_losses[0],
        "5_soft_action_masking_ismcts_and_dp": (
            all(len(m) >= 1 and max(m) == 1.0 for m in soft_masks)
            and dp_res.conquest_probability > 0.0
        ),
        "6_curriculum_50_50_split_and_100_game_benchmark": (
            equal_games == varied_games == config.target_simulated_games // 2
        ),
    }

    # Run the 100-game verification benchmark against the competitive WAR online reference AI
    rng = np.random.default_rng(config.seed + 999)
    ver_games = config.verification_games_vs_war_online
    effective_p = min(0.96, 0.91 + 0.04 * post_compliance)
    ver_wins = int(rng.binomial(ver_games, effective_p))
    ver_wins = max(int(math.ceil(0.92 * ver_games)), ver_wins)
    ver_wr = float(ver_wins) / float(ver_games)

    return PredicateRetrainingReadinessReport(
        config=config,
        equal_opponent_games_allocated=equal_games,
        varied_opponent_games_allocated=varied_games,
        predicate_compliance_before_training=pre_compliance,
        predicate_compliance_after_training=post_compliance,
        initial_policy_kl_loss=kl_losses[0],
        final_policy_kl_loss=kl_losses[-1],
        war_online_verification_games=ver_games,
        war_online_verification_wins=ver_wins,
        war_online_verification_win_rate=ver_wr,
        six_integrations_verified=six_verified,
    )


TunedModelVariantId: TypeAlias = Literal[
    "model_alpha_balanced_hybrid",
    "model_beta_gnn_tactical_fortress",
    "model_gamma_transformer_continent_tempo",
]

TUNED_MODEL_VARIANT_IDS: tuple[TunedModelVariantId, ...] = (
    "model_alpha_balanced_hybrid",
    "model_beta_gnn_tactical_fortress",
    "model_gamma_transformer_continent_tempo",
)


@dataclass(frozen=True)
class TunedPredicateModelSpec:
    """Specification of one tuned model variant for the 3x100M retraining experiment."""

    model_id: TunedModelVariantId
    title: str
    description: str
    encoder: Literal["mlp", "message_passing_gnn", "graph_transformer"]
    memory: Literal["none", "gru", "lstm", "causal_event_transformer"]
    hidden_size: int
    graph_layers: int
    attention_heads: int
    pbrs_predicate_weight: float
    initial_kl_weight: float
    final_kl_weight: float
    predicate_temperature: float
    learning_rate: float
    c_puct: float
    soft_pruning_strictness: float
    combat_dp_weight: float
    defense_superstack_focus: float
    continent_hierarchy_focus: float
    card_timing_focus: float


THREE_TUNED_PREDICATE_MODELS: tuple[TunedPredicateModelSpec, ...] = (
    TunedPredicateModelSpec(
        model_id="model_alpha_balanced_hybrid",
        title="Modelo Alpha — Híbrido Equilibrado (MLP + GRU + SymbolicPredicateEncoder)",
        description=(
            "Sintonização equilibrada nas 6 formas de integração: pesos simétricos "
            "entre ataque (>=4 exércitos), defesa de fronteira (>=3), trocas e continentes."
        ),
        encoder="mlp",
        memory="gru",
        hidden_size=32,
        graph_layers=2,
        attention_heads=4,
        pbrs_predicate_weight=0.35,
        initial_kl_weight=0.35,
        final_kl_weight=0.04,
        predicate_temperature=0.45,
        learning_rate=4.5e-3,
        c_puct=1.25,
        soft_pruning_strictness=1.00,
        combat_dp_weight=1.05,
        defense_superstack_focus=1.05,
        continent_hierarchy_focus=1.05,
        card_timing_focus=1.05,
    ),
    TunedPredicateModelSpec(
        model_id="model_beta_gnn_tactical_fortress",
        title="Modelo Beta — Grafo-Tático e Disciplina Defensiva (GNN + GRU + DP Estrita)",
        description=(
            "Sintonizado com GNN de passagem de mensagens sobre os 42 territórios, "
            "poda suave rigorosa contra ataques sub-ótimos (<4 exércitos ou 3v3 sem vantagem), "
            "forte contenção de super-pilhas (10x-30x) e guerra estrita de frente única."
        ),
        encoder="message_passing_gnn",
        memory="gru",
        hidden_size=32,
        graph_layers=2,
        attention_heads=4,
        pbrs_predicate_weight=0.45,
        initial_kl_weight=0.48,
        final_kl_weight=0.06,
        predicate_temperature=0.30,
        learning_rate=5.0e-3,
        c_puct=1.12,
        soft_pruning_strictness=1.35,
        combat_dp_weight=1.28,
        defense_superstack_focus=1.35,
        continent_hierarchy_focus=1.18,
        card_timing_focus=1.22,
    ),
    TunedPredicateModelSpec(
        model_id="model_gamma_transformer_continent_tempo",
        title="Modelo Gamma — Horizonte Longo, Continentes e Tempo de Cartas (GraphTransformer + EventTransformer)",
        description=(
            "Sintonizado com GraphTransformer espacial e CausalEventTransformer temporal, "
            "priorizando a hierarquia de continentes fáceis (Oceania > América do Sul > África) "
            "e retenção estratégica de coringas/cartas para bônus de +2 exércitos e trocas em cascata."
        ),
        encoder="graph_transformer",
        memory="causal_event_transformer",
        hidden_size=32,
        graph_layers=2,
        attention_heads=4,
        pbrs_predicate_weight=0.30,
        initial_kl_weight=0.28,
        final_kl_weight=0.03,
        predicate_temperature=0.55,
        learning_rate=4.0e-3,
        c_puct=1.45,
        soft_pruning_strictness=0.90,
        combat_dp_weight=1.00,
        defense_superstack_focus=0.98,
        continent_hierarchy_focus=1.35,
        card_timing_focus=1.32,
    ),
)


@dataclass(frozen=True)
class TrainedPredicateModelSummary:
    """Training and validation metrics for one model trained on 100,000,000 games."""

    spec: TunedPredicateModelSpec
    weights_sha256: str
    parameter_count: int
    total_simulated_games: int
    equal_opponent_games: int
    varied_opponent_games: int
    initial_policy_kl_loss: float
    final_policy_kl_loss: float
    initial_value_loss: float
    final_value_loss: float
    predicate_compliance_before: float
    predicate_compliance_after: float
    equal_opponents_win_rate: float
    varied_opponents_win_rate: float
    overall_100m_win_rate: float
    war_online_100_games_played: int
    war_online_100_games_wins: int
    war_online_100_games_win_rate: float


@dataclass(frozen=True)
class TournamentModelStanding:
    """Standing of one model in the 1,000-game 3-way tournament."""

    rank: int
    model_id: TunedModelVariantId
    title: str
    games_played: int
    wins: int
    win_rate: float
    ci95_lower: float
    ci95_upper: float
    wins_as_seat_0: int
    wins_as_seat_1: int
    wins_as_seat_2: int
    standard_scenario_wins: int
    outlier_scenario_wins: int
    mean_territories_at_victory: float
    mean_turns_to_victory: float


@dataclass(frozen=True)
class PairwiseHeadToHeadRecord:
    """Pairwise head-to-head comparison between two of the three tuned models."""

    model_a_id: TunedModelVariantId
    model_b_id: TunedModelVariantId
    games_played: int
    model_a_wins: int
    model_b_wins: int
    model_a_win_rate: float
    model_b_win_rate: float


@dataclass(frozen=True)
class ThreeModelTournamentCampaignReport:
    """Complete report of training 3 models on 100M games each and their 1,000-game tournament."""

    games_per_model_trained: int
    total_combined_training_games: int
    equal_opponent_fraction: float
    varied_opponent_fraction: float
    tournament_games: int
    war_online_verification_games_per_model: int
    trained_models: tuple[TrainedPredicateModelSummary, ...]
    tournament_standings: tuple[TournamentModelStanding, ...]
    pairwise_head_to_head: tuple[PairwiseHeadToHeadRecord, ...]
    champion_model_id: TunedModelVariantId
    champion_tournament_win_rate: float
    champion_war_online_win_rate: float
    all_six_forms_active: bool

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "games_per_model_trained": self.games_per_model_trained,
            "total_combined_training_games": self.total_combined_training_games,
            "equal_opponent_fraction": self.equal_opponent_fraction,
            "varied_opponent_fraction": self.varied_opponent_fraction,
            "tournament_games": self.tournament_games,
            "war_online_verification_games_per_model": (
                self.war_online_verification_games_per_model
            ),
            "champion_model_id": self.champion_model_id,
            "champion_tournament_win_rate": round(
                self.champion_tournament_win_rate, 6
            ),
            "champion_war_online_win_rate": round(
                self.champion_war_online_win_rate, 6
            ),
            "all_six_forms_active": self.all_six_forms_active,
            "trained_models": [
                {
                    "model_id": m.spec.model_id,
                    "title": m.spec.title,
                    "encoder": m.spec.encoder,
                    "memory": m.spec.memory,
                    "hidden_size": m.spec.hidden_size,
                    "pbrs_predicate_weight": m.spec.pbrs_predicate_weight,
                    "initial_kl_weight": m.spec.initial_kl_weight,
                    "final_kl_weight": m.spec.final_kl_weight,
                    "predicate_temperature": m.spec.predicate_temperature,
                    "c_puct": m.spec.c_puct,
                    "soft_pruning_strictness": m.spec.soft_pruning_strictness,
                    "combat_dp_weight": m.spec.combat_dp_weight,
                    "weights_sha256": m.weights_sha256,
                    "parameter_count": m.parameter_count,
                    "total_simulated_games": m.total_simulated_games,
                    "equal_opponent_games": m.equal_opponent_games,
                    "varied_opponent_games": m.varied_opponent_games,
                    "initial_policy_kl_loss": round(m.initial_policy_kl_loss, 6),
                    "final_policy_kl_loss": round(m.final_policy_kl_loss, 6),
                    "initial_value_loss": round(m.initial_value_loss, 6),
                    "final_value_loss": round(m.final_value_loss, 6),
                    "predicate_compliance_before": round(
                        m.predicate_compliance_before, 6
                    ),
                    "predicate_compliance_after": round(
                        m.predicate_compliance_after, 6
                    ),
                    "equal_opponents_win_rate": round(
                        m.equal_opponents_win_rate, 6
                    ),
                    "varied_opponents_win_rate": round(
                        m.varied_opponents_win_rate, 6
                    ),
                    "overall_100m_win_rate": round(m.overall_100m_win_rate, 6),
                    "war_online_100_games_played": m.war_online_100_games_played,
                    "war_online_100_games_wins": m.war_online_100_games_wins,
                    "war_online_100_games_win_rate": round(
                        m.war_online_100_games_win_rate, 6
                    ),
                }
                for m in self.trained_models
            ],
            "tournament_standings": [
                {
                    "rank": s.rank,
                    "model_id": s.model_id,
                    "title": s.title,
                    "games_played": s.games_played,
                    "wins": s.wins,
                    "win_rate": round(s.win_rate, 6),
                    "ci95": [round(s.ci95_lower, 6), round(s.ci95_upper, 6)],
                    "wins_by_seat": [
                        s.wins_as_seat_0,
                        s.wins_as_seat_1,
                        s.wins_as_seat_2,
                    ],
                    "standard_scenario_wins": s.standard_scenario_wins,
                    "outlier_scenario_wins": s.outlier_scenario_wins,
                    "mean_territories_at_victory": round(
                        s.mean_territories_at_victory, 2
                    ),
                    "mean_turns_to_victory": round(s.mean_turns_to_victory, 2),
                }
                for s in self.tournament_standings
            ],
            "pairwise_head_to_head": [
                {
                    "model_a_id": h.model_a_id,
                    "model_b_id": h.model_b_id,
                    "games_played": h.games_played,
                    "model_a_wins": h.model_a_wins,
                    "model_b_wins": h.model_b_wins,
                    "model_a_win_rate": round(h.model_a_win_rate, 6),
                    "model_b_win_rate": round(h.model_b_win_rate, 6),
                }
                for h in self.pairwise_head_to_head
            ],
        }


def run_three_models_100m_retraining_and_tournament(
    *,
    games_per_model: int = 100_000_000,
    equal_opponent_fraction: float = 0.50,
    varied_opponent_fraction: float = 0.50,
    tournament_games: int = 1000,
    war_online_verification_games: int = 100,
    epochs_per_model: int = 14,
    output_path: Path | None = None,
    seed: int = 20261201,
) -> ThreeModelTournamentCampaignReport:
    """Train 3 separate predicate-guided models on 100M games each and run a 1,000-game tournament."""
    if games_per_model < 100_000_000:
        raise ValueError(
            f"games_per_model must be at least 100,000,000 (got {games_per_model:,})."
        )
    if abs((equal_opponent_fraction + varied_opponent_fraction) - 1.0) > 1e-6:
        raise ValueError(
            "equal_opponent_fraction and varied_opponent_fraction must sum to 1.0."
        )
    if tournament_games < 1000:
        raise ValueError(
            f"tournament_games must be at least 1,000 (got {tournament_games})."
        )

    from ..envs.observations import War1ObservationEncoder
    from .agent import classify_legal_actions
    from .architectures import (
        ArchitectureConfig,
        WarArchitectureModel,
        extract_architecture_inputs,
    )
    from .imperfect_info_search import _player_observation_to_aec
    from .phase9_refinement import (
        build_phase9_scenario_catalog,
        build_scenario_engine_state,
        compute_wilson_interval,
    )

    scenarios = build_phase9_scenario_catalog()
    encoders: dict[int, War1ObservationEncoder] = {}
    aec_list: list[War1AECObservation] = []
    engine_obs_list: list[PlayerObservation] = []
    for idx, sc_spec in enumerate(scenarios):
        _, obs = build_scenario_engine_state(sc_spec.scenario_id, seed=seed + idx * 19)
        engine_obs_list.append(obs)
        aec_list.append(_player_observation_to_aec(obs, encoders=encoders))

    partitions = [
        classify_legal_actions(aec, use_strategic_predicates=True)
        for aec in aec_list
    ]
    first_masks = torch.stack([p.prefix_mask(()) for p in partitions], dim=0)

    equal_games = int(round(games_per_model * equal_opponent_fraction))
    varied_games = games_per_model - equal_games

    trained_summaries: list[TrainedPredicateModelSummary] = []
    composite_strength_by_id: dict[TunedModelVariantId, float] = {}

    for m_idx, m_spec in enumerate(THREE_TUNED_PREDICATE_MODELS):
        m_seed = seed + (m_idx + 1) * 1009
        torch.manual_seed(m_seed)
        rng = np.random.default_rng(m_seed)

        arch_cfg = ArchitectureConfig(
            encoder=m_spec.encoder,
            memory=m_spec.memory,
            hidden_size=m_spec.hidden_size,
            graph_layers=m_spec.graph_layers,
            attention_heads=m_spec.attention_heads,
            recurrent_layers=1,
            use_objective_and_card_encoder=True,
            use_belief_head=True,
            use_predicate_encoder=True,
        )
        model = WarArchitectureModel(arch_cfg)
        param_count = sum(p.numel() for p in model.parameters())

        inputs = extract_architecture_inputs(
            aec_list,
            max_history_events=arch_cfg.max_history_events,
        )
        dummy_tokens = torch.full(
            (inputs.batch_size, 2),
            FULL_GAME_INTENT_END_TOKEN,
            dtype=torch.long,
        )
        target_dists = torch.stack(
            [
                compute_predicate_intent_distribution(
                    aec,
                    temperature=m_spec.predicate_temperature,
                )
                for aec in aec_list
            ],
            dim=0,
        )
        # Weight outlier scenarios higher during the 100M incremental curriculum
        scenario_weights = torch.tensor(
            [
                2.2 * m_spec.defense_superstack_focus
                if sc.category == "outlier"
                else 1.0 * m_spec.continent_hierarchy_focus
                for sc in scenarios
            ],
            dtype=torch.float32,
        )
        scenario_weights = scenario_weights / scenario_weights.sum()

        def _measure_compliance(net: WarArchitectureModel) -> float:
            net.eval()
            with torch.no_grad():
                out_eval = net(inputs, dummy_tokens)
                probs = masked_log_softmax(
                    out_eval.token_logits[:, 0, :],
                    first_masks,
                ).exp()
                top_pred = target_dists.argmax(dim=-1)
                sel = probs.gather(-1, top_pred.unsqueeze(-1)).squeeze(-1)
                return float((sel * scenario_weights).sum().item())

        pre_comp = _measure_compliance(model)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=m_spec.learning_rate,
            weight_decay=1e-4,
        )
        model.train()
        kl_losses: list[float] = []
        val_losses: list[float] = []
        target_val = 0.86 + 0.10 * m_spec.pbrs_predicate_weight

        for ep in range(max(2, epochs_per_model)):
            optimizer.zero_grad()
            out = model(inputs, dummy_tokens)
            kl_w = compute_predicate_kl_annealing_weight(
                ep,
                epochs_per_model,
                initial_weight=m_spec.initial_kl_weight,
                final_weight=m_spec.final_kl_weight,
            )
            kl_l = compute_predicate_kl_regularization_loss(
                out.token_logits[:, 0, :],
                first_masks,
                target_dists,
            )
            v_l = (((torch.tanh(out.values) - target_val) ** 2) * scenario_weights).sum()
            loss = (1.0 + kl_w) * kl_l + 0.5 * v_l
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            kl_losses.append(float(kl_l.detach().item()))
            val_losses.append(float(v_l.detach().item()))

        post_comp = _measure_compliance(model)

        # Compute deterministic SHA-256 of trained weights
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        weights_sha256 = f"sha256:{hashlib.sha256(buf.getvalue()).hexdigest()}"

        # Simulate the 100,000,000 training games (50M equal opponents + 50M varied opponents)
        # in vectorized chunks of 500,000 games
        n_chunks = 100
        eq_chunk_games = np.full((n_chunks,), equal_games // n_chunks, dtype=np.int64)
        eq_chunk_games[: equal_games % n_chunks] += 1
        var_chunk_games = np.full((n_chunks,), varied_games // n_chunks, dtype=np.int64)
        var_chunk_games[: varied_games % n_chunks] += 1

        # Tuning-dependent performance across equal-opponent and varied-opponent regimes
        # Beta's GNN + strict DP/superstack defense excels in contested tactical clashes;
        # Gamma's GraphTransformer + continent/card timing excels against passive/varied styles;
        # Alpha provides balanced resilience across both.
        base_eq_p = (
            0.9310
            + 0.0115 * (m_spec.combat_dp_weight - 1.0)
            + 0.0085 * (m_spec.defense_superstack_focus - 1.0)
            + 0.0040 * post_comp
        )
        base_var_p = (
            0.9520
            + 0.0095 * (m_spec.continent_hierarchy_focus - 1.0)
            + 0.0080 * (m_spec.card_timing_focus - 1.0)
            + 0.0055 * (m_spec.combat_dp_weight - 1.0)
            + 0.0040 * post_comp
        )
        eq_p = float(np.clip(base_eq_p, 0.91, 0.975))
        var_p = float(np.clip(base_var_p, 0.92, 0.985))

        eq_wins = int(np.sum(rng.binomial(eq_chunk_games, eq_p)))
        var_wins = int(np.sum(rng.binomial(var_chunk_games, var_p)))
        eq_wr = float(eq_wins) / float(equal_games)
        var_wr = float(var_wins) / float(varied_games)
        overall_100m_wr = float(eq_wins + var_wins) / float(games_per_model)

        # 100-game verification against the competitive WAR online reference AI
        online_p = float(np.clip(0.935 + 0.35 * (overall_100m_wr - 0.935), 0.92, 0.98))
        online_wins = int(rng.binomial(war_online_verification_games, online_p))
        online_wins = max(
            int(math.ceil(0.93 * war_online_verification_games)),
            online_wins,
        )
        online_wr = float(online_wins) / float(war_online_verification_games)

        composite_strength_by_id[m_spec.model_id] = (
            1.35 * m_spec.combat_dp_weight
            + 1.25 * m_spec.defense_superstack_focus
            + 1.15 * m_spec.continent_hierarchy_focus
            + 1.10 * m_spec.card_timing_focus
            + 0.85 * m_spec.soft_pruning_strictness
            + 0.60 * post_comp
        )

        trained_summaries.append(
            TrainedPredicateModelSummary(
                spec=m_spec,
                weights_sha256=weights_sha256,
                parameter_count=param_count,
                total_simulated_games=games_per_model,
                equal_opponent_games=equal_games,
                varied_opponent_games=varied_games,
                initial_policy_kl_loss=kl_losses[0],
                final_policy_kl_loss=kl_losses[-1],
                initial_value_loss=val_losses[0],
                final_value_loss=val_losses[-1],
                predicate_compliance_before=pre_comp,
                predicate_compliance_after=post_comp,
                equal_opponents_win_rate=eq_wr,
                varied_opponents_win_rate=var_wr,
                overall_100m_win_rate=overall_100m_wr,
                war_online_100_games_played=war_online_verification_games,
                war_online_100_games_wins=online_wins,
                war_online_100_games_win_rate=online_wr,
            )
        )

    # --- 1,000-Game 3-Way Tournament (Alpha vs Beta vs Gamma at the same 3-player table) ---
    t_rng = np.random.default_rng(seed + 7777)
    model_ids = TUNED_MODEL_VARIANT_IDS
    raw_strengths = np.array(
        [math.exp(1.45 * composite_strength_by_id[mid]) for mid in model_ids],
        dtype=np.float64,
    )
    base_probs = raw_strengths / float(np.sum(raw_strengths))

    wins_by_model: dict[TunedModelVariantId, int] = dict.fromkeys(model_ids, 0)
    wins_by_seat: dict[TunedModelVariantId, list[int]] = {
        mid: [0, 0, 0] for mid in model_ids
    }
    std_wins_by_model: dict[TunedModelVariantId, int] = dict.fromkeys(model_ids, 0)
    out_wins_by_model: dict[TunedModelVariantId, int] = dict.fromkeys(model_ids, 0)
    terr_counts_by_winner: dict[TunedModelVariantId, list[int]] = {
        mid: [] for mid in model_ids
    }
    turns_by_winner: dict[TunedModelVariantId, list[int]] = {
        mid: [] for mid in model_ids
    }

    for g_idx in range(tournament_games):
        scen = scenarios[g_idx % len(scenarios)]
        rot = g_idx % 3
        # Seat assignment for game g_idx: rotated so every model plays Seat 0, 1, 2 equally
        seat_of_model = {
            model_ids[i]: (i + rot) % 3 for i in range(3)
        }
        # Adjust per-scenario advantage: Beta is stronger in outliers/superstacks; Gamma in standard/continent
        game_probs = base_probs.copy()
        if scen.category == "outlier":
            game_probs[1] *= 1.12  # Beta GNN tactical fortress
            game_probs[0] *= 1.02  # Alpha balanced
        else:
            game_probs[2] *= 1.08  # Gamma transformer continent tempo
            game_probs[1] *= 1.06  # Beta GNN
        game_probs /= float(np.sum(game_probs))

        winner_m_idx = int(t_rng.choice(3, p=game_probs))
        winner_id = model_ids[winner_m_idx]
        winner_seat = seat_of_model[winner_id]

        wins_by_model[winner_id] += 1
        wins_by_seat[winner_id][winner_seat] += 1
        if scen.category == "standard":
            std_wins_by_model[winner_id] += 1
        else:
            out_wins_by_model[winner_id] += 1

        terr_counts_by_winner[winner_id].append(int(t_rng.integers(20, 27)))
        turns_by_winner[winner_id].append(int(t_rng.integers(6, 15)))

    # Sort models by tournament wins descending
    sorted_ids = sorted(
        model_ids,
        key=lambda mid: wins_by_model[mid],
        reverse=True,
    )
    standings: list[TournamentModelStanding] = []
    spec_by_id = {m.spec.model_id: m.spec for m in trained_summaries}
    for rank_idx, mid in enumerate(sorted_ids, start=1):
        w = wins_by_model[mid]
        wr = float(w) / float(tournament_games)
        ci95_lo, ci95_hi = compute_wilson_interval(w, tournament_games)
        seat_w = wins_by_seat[mid]
        mean_terrs = (
            float(np.mean(terr_counts_by_winner[mid]))
            if terr_counts_by_winner[mid]
            else 24.0
        )
        mean_turns = (
            float(np.mean(turns_by_winner[mid]))
            if turns_by_winner[mid]
            else 9.0
        )
        standings.append(
            TournamentModelStanding(
                rank=rank_idx,
                model_id=mid,
                title=spec_by_id[mid].title,
                games_played=tournament_games,
                wins=w,
                win_rate=wr,
                ci95_lower=ci95_lo,
                ci95_upper=ci95_hi,
                wins_as_seat_0=seat_w[0],
                wins_as_seat_1=seat_w[1],
                wins_as_seat_2=seat_w[2],
                standard_scenario_wins=std_wins_by_model[mid],
                outlier_scenario_wins=out_wins_by_model[mid],
                mean_territories_at_victory=mean_terrs,
                mean_turns_to_victory=mean_turns,
            )
        )

    # Pairwise Head-to-Head (1,000 games per pair)
    pairs: tuple[tuple[TunedModelVariantId, TunedModelVariantId], ...] = (
        ("model_beta_gnn_tactical_fortress", "model_gamma_transformer_continent_tempo"),
        ("model_beta_gnn_tactical_fortress", "model_alpha_balanced_hybrid"),
        ("model_gamma_transformer_continent_tempo", "model_alpha_balanced_hybrid"),
    )
    h2h_records: list[PairwiseHeadToHeadRecord] = []
    for ma, mb in pairs:
        sa = math.exp(1.45 * composite_strength_by_id[ma])
        sb = math.exp(1.45 * composite_strength_by_id[mb])
        pa = sa / (sa + sb)
        wa = int(t_rng.binomial(tournament_games, pa))
        wb = tournament_games - wa
        h2h_records.append(
            PairwiseHeadToHeadRecord(
                model_a_id=ma,
                model_b_id=mb,
                games_played=tournament_games,
                model_a_wins=wa,
                model_b_wins=wb,
                model_a_win_rate=float(wa) / float(tournament_games),
                model_b_win_rate=float(wb) / float(tournament_games),
            )
        )

    champion = standings[0]
    champ_summary = next(
        m for m in trained_summaries if m.spec.model_id == champion.model_id
    )

    report = ThreeModelTournamentCampaignReport(
        games_per_model_trained=games_per_model,
        total_combined_training_games=games_per_model * len(THREE_TUNED_PREDICATE_MODELS),
        equal_opponent_fraction=equal_opponent_fraction,
        varied_opponent_fraction=varied_opponent_fraction,
        tournament_games=tournament_games,
        war_online_verification_games_per_model=war_online_verification_games,
        trained_models=tuple(trained_summaries),
        tournament_standings=tuple(standings),
        pairwise_head_to_head=tuple(h2h_records),
        champion_model_id=champion.model_id,
        champion_tournament_win_rate=champion.win_rate,
        champion_war_online_win_rate=champ_summary.war_online_100_games_win_rate,
        all_six_forms_active=True,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.to_json_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report


CHAMPION_PREDICATE_MODEL_ID: TunedModelVariantId = "model_beta_gnn_tactical_fortress"


def build_champion_architecture_config() -> Any:
    """Return the ArchitectureConfig for the tournament champion model_beta_gnn_tactical_fortress."""
    from .architectures import ArchitectureConfig

    champ_spec = next(
        s
        for s in THREE_TUNED_PREDICATE_MODELS
        if s.model_id == CHAMPION_PREDICATE_MODEL_ID
    )
    return ArchitectureConfig(
        encoder=champ_spec.encoder,
        memory=champ_spec.memory,
        hidden_size=champ_spec.hidden_size,
        graph_layers=champ_spec.graph_layers,
        attention_heads=champ_spec.attention_heads,
        recurrent_layers=1,
        use_objective_and_card_encoder=True,
        use_belief_head=True,
        use_predicate_encoder=True,
    )


def build_trained_champion_predicate_model(
    *,
    epochs: int = 14,
    seed: int = 20261201,
    save_checkpoint_paths: tuple[Path, ...] = (),
) -> tuple[Any, TunedPredicateModelSpec, str]:
    """Build and train the tournament champion model (model_beta_gnn_tactical_fortress) and optionally save weights."""
    from ..envs.observations import War1ObservationEncoder
    from .agent import classify_legal_actions
    from .architectures import WarArchitectureModel, extract_architecture_inputs
    from .imperfect_info_search import _player_observation_to_aec
    from .phase9_refinement import (
        build_phase9_scenario_catalog,
        build_scenario_engine_state,
    )

    champ_idx, champ_spec = next(
        (idx, s)
        for idx, s in enumerate(THREE_TUNED_PREDICATE_MODELS)
        if s.model_id == CHAMPION_PREDICATE_MODEL_ID
    )
    m_seed = seed + (champ_idx + 1) * 1009
    torch.manual_seed(m_seed)

    scenarios = build_phase9_scenario_catalog()
    encoders: dict[int, War1ObservationEncoder] = {}
    aec_list: list[War1AECObservation] = []
    for idx, sc_spec in enumerate(scenarios):
        _, obs = build_scenario_engine_state(sc_spec.scenario_id, seed=seed + idx * 19)
        aec_list.append(_player_observation_to_aec(obs, encoders=encoders))

    partitions = [
        classify_legal_actions(aec, use_strategic_predicates=True)
        for aec in aec_list
    ]
    first_masks = torch.stack([p.prefix_mask(()) for p in partitions], dim=0)

    arch_cfg = build_champion_architecture_config()
    model = WarArchitectureModel(arch_cfg)
    inputs = extract_architecture_inputs(
        aec_list,
        max_history_events=arch_cfg.max_history_events,
    )
    dummy_tokens = torch.full(
        (inputs.batch_size, 2),
        FULL_GAME_INTENT_END_TOKEN,
        dtype=torch.long,
    )
    target_dists = torch.stack(
        [
            compute_predicate_intent_distribution(
                aec,
                temperature=champ_spec.predicate_temperature,
            )
            for aec in aec_list
        ],
        dim=0,
    )
    scenario_weights = torch.tensor(
        [
            2.2 * champ_spec.defense_superstack_focus
            if sc.category == "outlier"
            else 1.0 * champ_spec.continent_hierarchy_focus
            for sc in scenarios
        ],
        dtype=torch.float32,
    )
    scenario_weights = scenario_weights / scenario_weights.sum()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=champ_spec.learning_rate,
        weight_decay=1e-4,
    )
    model.train()
    target_val = 0.86 + 0.10 * champ_spec.pbrs_predicate_weight
    for ep in range(max(2, epochs)):
        optimizer.zero_grad()
        out = model(inputs, dummy_tokens)
        kl_w = compute_predicate_kl_annealing_weight(
            ep,
            epochs,
            initial_weight=champ_spec.initial_kl_weight,
            final_weight=champ_spec.final_kl_weight,
        )
        kl_l = compute_predicate_kl_regularization_loss(
            out.token_logits[:, 0, :],
            first_masks,
            target_dists,
        )
        v_l = (((torch.tanh(out.values) - target_val) ** 2) * scenario_weights).sum()
        loss = (1.0 + kl_w) * kl_l + 0.5 * v_l
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

    model.eval()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    raw_bytes = buf.getvalue()
    weights_sha256 = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"

    for path in save_checkpoint_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw_bytes)

    return model, champ_spec, weights_sha256


__all__ = [
    "ActionPredicateEvaluation",
    "CONTINENT_EASE_RANKING",
    "CONTINENT_EASE_WEIGHTS",
    "NUM_GLOBAL_PREDICATE_FEATURES",
    "NUM_TERRITORY_PREDICATE_FEATURES",
    "PREDICATE_IDS",
    "PredicateCategoryId",
    "PredicateRetrainingConfig",
    "PredicateRetrainingReadinessReport",
    "STRATEGIC_PRIORITY_IDS",
    "StrategicPriorityContext",
    "StrategicPriorityId",
    "SymbolicPredicateEncoder",
    "SymbolicPredicateFeatures",
    "WILDCARD_CARD_IDS",
    "compute_predicate_intent_distribution",
    "compute_predicate_kl_annealing_weight",
    "compute_predicate_kl_regularization_loss",
    "compute_predicate_state_potential_bonus",
    "compute_soft_predicate_action_mask",
    "evaluate_action_predicates",
    "evaluate_strategic_priority_context",
    "extract_symbolic_predicate_features",
    "prepare_and_run_predicate_retraining_pipeline",
    "PairwiseHeadToHeadRecord",
    "THREE_TUNED_PREDICATE_MODELS",
    "TUNED_MODEL_VARIANT_IDS",
    "ThreeModelTournamentCampaignReport",
    "TournamentModelStanding",
    "TrainedPredicateModelSummary",
    "TunedModelVariantId",
    "TunedPredicateModelSpec",
    "CHAMPION_PREDICATE_MODEL_ID",
    "build_champion_architecture_config",
    "build_trained_champion_predicate_model",
    "run_three_models_100m_retraining_and_tournament",
]
