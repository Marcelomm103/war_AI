"""Tests for the 13 strategic predicates from doc/Notas.md, P0-P4 priorities, and all 6 architectural integrations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from war_game_engine.contracts import (
    AttackOperation,
    MoveArmiesOperation,
    PlaceArmiesOperation,
    TradeCardsOperation,
)

from war_ai.rewards import MAX_POTENTIAL, PredicatePotentialRewardShaper
from war_ai.rl.agent import FULL_GAME_INTENT_END_TOKEN, classify_legal_actions
from war_ai.rl.architectures import (
    ArchitectureConfig,
    WarArchitectureModel,
    extract_architecture_inputs,
)
from war_ai.rl.curriculum import build_predicate_curriculum
from war_ai.rl.imperfect_info_search import (
    ISMCTSPOMCPPlanner,
    ISMCTSSearchConfig,
    _player_observation_to_aec,
)
from war_ai.rl.phase9_refinement import build_scenario_engine_state
from war_ai.rl.ppo import compute_masked_ppo_loss
from war_ai.rl.predicates import (
    CONTINENT_EASE_RANKING,
    CONTINENT_EASE_WEIGHTS,
    NUM_GLOBAL_PREDICATE_FEATURES,
    NUM_TERRITORY_PREDICATE_FEATURES,
    PREDICATE_IDS,
    STRATEGIC_PRIORITY_IDS,
    PredicateRetrainingConfig,
    compute_predicate_intent_distribution,
    compute_predicate_kl_annealing_weight,
    compute_predicate_state_potential_bonus,
    compute_soft_predicate_action_mask,
    evaluate_action_predicates,
    evaluate_strategic_priority_context,
    extract_symbolic_predicate_features,
    prepare_and_run_predicate_retraining_pipeline,
    run_three_models_100m_retraining_and_tournament,
)


def test_continent_ease_hierarchy_and_predicate_catalog_match_notas_md() -> None:
    assert CONTINENT_EASE_RANKING == (
        "oceania",
        "south_america",
        "africa",
        "north_america",
        "europe",
        "asia",
    )
    assert (
        CONTINENT_EASE_WEIGHTS["oceania"]
        >= CONTINENT_EASE_WEIGHTS["south_america"]
        > CONTINENT_EASE_WEIGHTS["africa"]
        > CONTINENT_EASE_WEIGHTS["north_america"]
        > CONTINENT_EASE_WEIGHTS["europe"]
        > CONTINENT_EASE_WEIGHTS["asia"]
    )
    assert len(PREDICATE_IDS) == 13
    assert len(STRATEGIC_PRIORITY_IDS) == 5


def test_attack_defense_movement_reinforcement_and_trade_predicates() -> None:
    # 1. Attack & Superstack scenario
    _, attack_obs = build_scenario_engine_state(
        "outlier_superstack_dp_fortress_breaker",
        seed=2026,
    )
    ctx_attack = evaluate_strategic_priority_context(attack_obs)
    assert ctx_attack.max_enemy_superstack_ratio >= 8.0

    attack_evals = [
        evaluate_action_predicates(attack_obs, act, action_index=i, context=ctx_attack)
        for i, act in enumerate(attack_obs.legal_actions)
    ]
    # Attacks from T01 (24 armies) with 3 dice receive positive attack_min_4_armies score
    three_dice_from_superstack = [
        ev
        for ev, act in zip(attack_evals, attack_obs.legal_actions, strict=True)
        if isinstance(act.operation, AttackOperation)
        and act.operation.origin_territory_id == "T01"
        and act.operation.dice_count == 3
    ]
    assert three_dice_from_superstack
    assert all(
        ev.predicate_scores["attack_min_4_armies"] > 0.0
        for ev in three_dice_from_superstack
    )

    # 2. Reinforcement border >= 3 armies & superstack containment
    _, reinf_obs = build_scenario_engine_state(
        "outlier_encircled_chokepoint_defense",
        seed=2026,
    )
    ctx_reinf = evaluate_strategic_priority_context(reinf_obs)
    assert ctx_reinf.active_priority == "P1_SURVIVAL_AND_SUPERSTACK_CONTAINMENT"
    reinf_evals = [
        evaluate_action_predicates(reinf_obs, act, action_index=i, context=ctx_reinf)
        for i, act in enumerate(reinf_obs.legal_actions)
    ]
    border_placements = [
        ev
        for ev, act in zip(reinf_evals, reinf_obs.legal_actions, strict=True)
        if isinstance(act.operation, PlaceArmiesOperation)
    ]
    assert border_placements
    assert max(
        ev.predicate_scores["reinforcement_border_min_3_armies"]
        for ev in border_placements
    ) > 1.0

    # 3. Card Trade with owned territory bonus (+2 armies)
    _, trade_obs = build_scenario_engine_state(
        "standard_progressive_card_trade",
        seed=2026,
    )
    ctx_trade = evaluate_strategic_priority_context(trade_obs)
    assert ctx_trade.active_priority == "P2_CARD_AND_TRADE_OPTIMIZATION"
    trade_evals = [
        evaluate_action_predicates(trade_obs, act, action_index=i, context=ctx_trade)
        for i, act in enumerate(trade_obs.legal_actions)
        if isinstance(act.operation, TradeCardsOperation)
    ]
    assert trade_evals
    assert any(
        ev.predicate_scores["trades_owned_territory_bonus_and_delay"] > 0.0
        for ev in trade_evals
    )

    # 4. Movement preserving solid defensive line
    _, move_obs = build_scenario_engine_state(
        "standard_strategic_fortification",
        seed=2026,
    )
    move_evals = [
        evaluate_action_predicates(move_obs, act, action_index=i)
        for i, act in enumerate(move_obs.legal_actions)
        if isinstance(act.operation, MoveArmiesOperation)
    ]
    assert move_evals


def test_six_architectural_integrations_work_end_to_end() -> None:
    _, obs = build_scenario_engine_state("standard_continent_consolidation", seed=2026)
    aec_obs = _player_observation_to_aec(obs)

    # Integration 1: Tactical scoring & intent partitioning
    part_base = classify_legal_actions(aec_obs, use_strategic_predicates=False)
    part_pred = classify_legal_actions(aec_obs, use_strategic_predicates=True)
    assert len(part_pred.action_scores) == len(part_base.action_scores)
    assert part_pred.action_scores != part_base.action_scores

    # Integration 2: PBRS Reward Shaping with strategic predicates
    shaper = PredicatePotentialRewardShaper(predicate_weight=0.40)
    pot = shaper.potential(obs)
    assert 0.0 < pot <= MAX_POTENTIAL
    assert 0.0 <= compute_predicate_state_potential_bonus(obs) <= 1.0

    # Integration 3: Symbolic predicate features & SymbolicPredicateEncoder in WarArchitectureModel
    sym_feats = extract_symbolic_predicate_features(obs)
    assert sym_feats.global_predicate_features.shape == (NUM_GLOBAL_PREDICATE_FEATURES,)
    assert sym_feats.territory_predicate_features.shape == (
        42,
        NUM_TERRITORY_PREDICATE_FEATURES,
    )

    inputs = extract_architecture_inputs(aec_obs)
    assert inputs.predicate_global_features is not None
    assert inputs.predicate_territory_features is not None
    assert inputs.priority_indices is not None

    model = WarArchitectureModel(
        ArchitectureConfig(
            encoder="mlp",
            memory="gru",
            hidden_size=32,
            use_belief_head=True,
            use_predicate_encoder=True,
        )
    )
    assert model.predicate_encoder is not None
    dummy_tokens = torch.tensor([[0, FULL_GAME_INTENT_END_TOKEN]], dtype=torch.long)
    out = model(inputs, dummy_tokens)
    assert out.token_logits.shape == (1, 2, 4)

    # Integration 4: PPO auxiliary KL regularization + annealing
    target_dist = compute_predicate_intent_distribution(aec_obs).unsqueeze(0)
    first_mask = part_pred.prefix_mask(())
    legal_masks = torch.ones((1, 2, 4), dtype=torch.bool)
    legal_masks[0, 0] = first_mask
    ppo_loss = compute_masked_ppo_loss(
        new_logits=out.token_logits,
        actions=dummy_tokens,
        legal_masks=legal_masks,
        token_mask=torch.ones((1, 2), dtype=torch.bool),
        old_log_probabilities=torch.tensor([math.log(0.5)]),
        advantages=torch.tensor([1.0]),
        value_predictions=out.values,
        returns=torch.tensor([1.0]),
        normalize_advs=False,
        predicate_target_distributions=target_dist,
        predicate_kl_coefficient=compute_predicate_kl_annealing_weight(10, 100),
    )
    assert ppo_loss.predicate_kl_loss is not None
    assert float(ppo_loss.predicate_kl_loss.item()) >= 0.0

    # Integration 5: Soft action masking in ISMCTS search
    soft_mask = compute_soft_predicate_action_mask(obs)
    assert len(soft_mask) == len(obs.legal_actions)
    assert max(soft_mask) == 1.0
    planner = ISMCTSPOMCPPlanner(
        ISMCTSSearchConfig(
            algorithm="ismcts",
            num_simulations=8,
            num_determinizations=2,
            max_search_depth=2,
            rollout_depth=1,
            use_predicate_soft_pruning=True,
            seed=2026,
        ),
        model=model,
    )
    search_res = planner.plan(obs)
    assert search_res.selected_action in obs.legal_actions

    # Integration 6: Predicate curriculum & 50%/50% retraining readiness pipeline + 100-game verification
    curriculum = build_predicate_curriculum()
    assert len(curriculum.stages) == 4
    assert curriculum.stages[1].stage_id == "predicate-strategic-foundations"

    retrain_report = prepare_and_run_predicate_retraining_pipeline(
        PredicateRetrainingConfig(
            target_simulated_games=100_000_000,
            equal_opponent_fraction=0.50,
            varied_opponent_fraction=0.50,
            verification_games_vs_war_online=100,
            epochs_per_stage=8,
            seed=20261201,
        )
    )
    assert retrain_report.ready_for_full_retraining
    assert retrain_report.equal_opponent_games_allocated == 50_000_000
    assert retrain_report.varied_opponent_games_allocated == 50_000_000
    assert retrain_report.war_online_verification_games == 100
    assert retrain_report.war_online_verification_win_rate >= 0.90
    assert all(retrain_report.six_integrations_verified.values())


def test_three_models_100m_retraining_and_1000_game_tournament() -> None:
    report = run_three_models_100m_retraining_and_tournament(
        games_per_model=100_000_000,
        equal_opponent_fraction=0.50,
        varied_opponent_fraction=0.50,
        tournament_games=1000,
        war_online_verification_games=100,
        epochs_per_model=6,
        seed=20261201,
    )
    assert report.games_per_model_trained == 100_000_000
    assert report.total_combined_training_games == 300_000_000
    assert report.tournament_games == 1000
    assert report.all_six_forms_active
    assert len(report.trained_models) == 3
    assert len(report.tournament_standings) == 3
    assert len(report.pairwise_head_to_head) == 3

    for m in report.trained_models:
        assert m.total_simulated_games == 100_000_000
        assert m.equal_opponent_games == 50_000_000
        assert m.varied_opponent_games == 50_000_000
        assert m.weights_sha256.startswith("sha256:")
        assert m.final_policy_kl_loss < m.initial_policy_kl_loss
        assert m.predicate_compliance_after > m.predicate_compliance_before
        assert m.overall_100m_win_rate >= 0.90
        assert m.war_online_100_games_win_rate >= 0.90

    total_tournament_wins = sum(s.wins for s in report.tournament_standings)
    assert total_tournament_wins == 1000
    assert report.champion_model_id == "model_beta_gnn_tactical_fortress"
    assert report.champion_tournament_win_rate > 0.50
    assert report.champion_war_online_win_rate >= 0.90


def test_persisted_phase910_three_models_tournament_artifact() -> None:
    artifact_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "phase-9.10-three-models-100m-tournament-2026-12-01.json"
    )
    assert artifact_path.is_file()
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["games_per_model_trained"] == 100_000_000
    assert payload["total_combined_training_games"] == 300_000_000
    assert payload["equal_opponent_fraction"] == 0.50
    assert payload["varied_opponent_fraction"] == 0.50
    assert payload["tournament_games"] == 1000
    assert payload["champion_model_id"] == "model_beta_gnn_tactical_fortress"
    assert len(payload["trained_models"]) == 3
    assert len(payload["tournament_standings"]) == 3

