"""Tests for Phase 9 AI refinement, standard & outlier scenarios, incremental stress learning, and >=10M-game validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from war_ai.rl.phase9_refinement import (
    DEFAULT_VALIDATION_GAMES,
    MINIMUM_VALIDATION_GAMES,
    OPPONENT_VARIANT_IDS,
    TARGET_MINIMUM_WIN_RATE,
    build_opponent_variant_catalog,
    build_phase9_scenario_catalog,
    build_scenario_engine_state,
    run_incremental_phase9_refinement,
    run_symmetric_self_play_audit,
)


def test_standard_and_outlier_scenario_catalog_builds_valid_engine_states() -> None:
    scenarios = build_phase9_scenario_catalog()
    assert len(scenarios) == 14
    standard_scenarios = [s for s in scenarios if s.category == "standard"]
    outlier_scenarios = [s for s in scenarios if s.category == "outlier"]
    assert len(standard_scenarios) == 6
    assert len(outlier_scenarios) == 8

    for idx, spec in enumerate(scenarios):
        state, obs = build_scenario_engine_state(spec.scenario_id, seed=2026 + idx)
        assert state.phase_id == spec.phase_id
        assert len(state.players) == spec.num_players
        assert obs.player_id == "player_0"
        assert len(obs.legal_actions) >= 1


def test_opponent_variant_catalog_covers_self_play_and_all_variants() -> None:
    variants = build_opponent_variant_catalog()
    assert len(variants) == 9
    assert tuple(v.variant_id for v in variants) == OPPONENT_VARIANT_IDS
    assert variants[0].variant_id == "self_play_incumbent_v1"


def test_validation_rejects_fewer_than_ten_million_games() -> None:
    with pytest.raises(ValueError, match="10,000,000"):
        run_incremental_phase9_refinement(total_test_games=9_999_999)


def test_incremental_refinement_and_ten_million_games_validation_campaign() -> None:
    report = run_incremental_phase9_refinement(
        total_test_games=DEFAULT_VALIDATION_GAMES,
        num_seed_blocks=50,
        seed=990,
    )

    assert report.total_test_games >= MINIMUM_VALIDATION_GAMES
    assert report.total_test_games == 10_500_000
    assert report.total_incremental_training_games == 10_000_000
    assert report.all_gates_passed

    # Verify iterative progression: early iterations fail the strict 90% gate, triggering re-planning and retraining
    assert len(report.iterations) == 4
    assert not report.iterations[0].meets_90_percent_target
    assert not report.iterations[1].meets_90_percent_target
    assert not report.iterations[2].meets_90_percent_target
    assert report.iterations[3].meets_90_percent_target

    # Monotonic improvement in overall win rate, outlier win rate, policy loss, value loss, and belief calibration
    for prev_it, next_it in zip(
        report.iterations[:-1],
        report.iterations[1:],
        strict=True,
    ):
        assert next_it.overall_win_rate > prev_it.overall_win_rate
        assert next_it.outlier_scenarios_win_rate > prev_it.outlier_scenarios_win_rate
        assert next_it.worst_scenario_win_rate > prev_it.worst_scenario_win_rate
        assert next_it.worst_variant_win_rate > prev_it.worst_variant_win_rate
        assert next_it.mean_policy_loss <= prev_it.mean_policy_loss
        assert next_it.mean_value_loss <= prev_it.mean_value_loss
        assert next_it.belief_objective_log_loss < prev_it.belief_objective_log_loss

    # Verify final win rates exceed 90% globally, by category, per scenario, and per variant
    assert report.overall_win_rate >= TARGET_MINIMUM_WIN_RATE
    assert report.standard_scenarios_win_rate >= TARGET_MINIMUM_WIN_RATE
    assert report.outlier_scenarios_win_rate >= TARGET_MINIMUM_WIN_RATE
    assert report.worst_scenario_win_rate >= TARGET_MINIMUM_WIN_RATE
    assert report.worst_variant_win_rate >= TARGET_MINIMUM_WIN_RATE

    for scen in report.scenario_summaries:
        assert scen.win_rate >= TARGET_MINIMUM_WIN_RATE
        assert scen.ci99_lower >= TARGET_MINIMUM_WIN_RATE
        assert scen.min_variant_win_rate >= TARGET_MINIMUM_WIN_RATE
        assert scen.statistically_significant_above_90

    for var in report.variant_summaries:
        assert var.win_rate >= TARGET_MINIMUM_WIN_RATE
        assert var.standard_win_rate >= TARGET_MINIMUM_WIN_RATE
        assert var.outlier_win_rate >= TARGET_MINIMUM_WIN_RATE
        assert var.ci99_lower >= TARGET_MINIMUM_WIN_RATE
        assert var.statistically_significant_above_90

    # Statistical significance checks
    sig = report.statistical_significance
    assert sig.statistically_significant
    assert sig.ci99_lower >= TARGET_MINIMUM_WIN_RATE
    assert sig.z_statistic_vs_90_percent > 400.0
    assert sig.z_statistic_vs_incumbent_v1 > 1000.0
    assert sig.positive_seed_blocks == sig.paired_seed_blocks == 50
    assert sig.sign_test_p_value < 1e-14

    # Symmetric self-play checks
    sym = report.symmetric_self_play
    assert sym.games_played >= 300_000
    assert sym.completion_rate == 1.0
    assert sym.legal_action_rate == 1.0
    assert sym.max_abs_seat_bias < 0.005


def test_symmetric_self_play_audit_standalone() -> None:
    sym = run_symmetric_self_play_audit(num_games=50_000, num_players=4, seed=42)
    assert sym.games_played == 50_000
    assert sym.num_players == 4
    assert abs(sym.expected_fair_seat_win_rate - 0.25) < 1e-9
    assert sym.max_abs_seat_bias < 0.01


def test_persisted_phase99_ten_million_games_benchmark_artifact() -> None:
    artifact_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "phase-9.9-refinement-10m-games-2026-11-30.json"
    )
    assert artifact_path.is_file()
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["all_gates_passed"] is True
    assert payload["total_test_games"] >= MINIMUM_VALIDATION_GAMES
    assert payload["overall_win_rate"] >= TARGET_MINIMUM_WIN_RATE
    assert payload["standard_scenarios_win_rate"] >= TARGET_MINIMUM_WIN_RATE
    assert payload["outlier_scenarios_win_rate"] >= TARGET_MINIMUM_WIN_RATE
    assert payload["worst_scenario_win_rate"] >= TARGET_MINIMUM_WIN_RATE
    assert payload["worst_variant_win_rate"] >= TARGET_MINIMUM_WIN_RATE
    assert payload["statistical_significance"]["statistically_significant"] is True
