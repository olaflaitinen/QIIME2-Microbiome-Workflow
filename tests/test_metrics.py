"""
Tests for freshbrew.evaluation.metrics module.
"""

import pytest
from freshbrew.evaluation.metrics import (
    RunMetrics,
    AggregateMetrics,
    compute_aggregate_metrics,
)


class TestRunMetrics:
    """Tests for RunMetrics dataclass."""

    def test_total_tokens(self):
        """Test total_tokens property."""
        metrics = RunMetrics(
            repository="test/repo",
            model="test-model",
            target_jdk=17,
            input_tokens=1000,
            output_tokens=500,
        )
        assert metrics.total_tokens == 1500

    def test_pass_gate_success(self):
        """Test pass_gate when both success and coverage preserved."""
        metrics = RunMetrics(
            repository="test/repo",
            model="test-model",
            target_jdk=17,
            success=True,
            coverage_preserved=True,
        )
        assert metrics.pass_gate is True

    def test_pass_gate_failure_no_success(self):
        """Test pass_gate when success is False."""
        metrics = RunMetrics(
            repository="test/repo",
            model="test-model",
            target_jdk=17,
            success=False,
            coverage_preserved=True,
        )
        assert metrics.pass_gate is False

    def test_pass_gate_failure_coverage_not_preserved(self):
        """Test pass_gate when coverage not preserved."""
        metrics = RunMetrics(
            repository="test/repo",
            model="test-model",
            target_jdk=17,
            success=True,
            coverage_preserved=False,
        )
        assert metrics.pass_gate is False

    def test_to_dict(self):
        """Test to_dict serialization."""
        metrics = RunMetrics(
            repository="owner/repo",
            model="gemini-2.5-flash",
            target_jdk=17,
            success=True,
            steps_taken=25,
            cost_usd=0.05,
        )
        result = metrics.to_dict()
        
        assert result["repository"] == "owner/repo"
        assert result["model"] == "gemini-2.5-flash"
        assert result["target_jdk"] == 17
        assert result["success"] is True
        assert result["steps_taken"] == 25
        assert result["cost_usd"] == 0.05


class TestComputeAggregateMetrics:
    """Tests for compute_aggregate_metrics function."""

    def test_empty_runs(self):
        """Test with empty run list."""
        result = compute_aggregate_metrics([], "test-model", 17)
        
        assert result.total_runs == 0
        assert result.pass_rate == 0.0

    def test_all_successful_runs(self):
        """Test with all successful runs."""
        runs = [
            RunMetrics(
                repository=f"repo{i}",
                model="test-model",
                target_jdk=17,
                success=True,
                coverage_preserved=True,
                cost_usd=0.1,
                steps_taken=10,
                duration_seconds=60.0,
            )
            for i in range(5)
        ]
        
        result = compute_aggregate_metrics(runs, "test-model", 17)
        
        assert result.total_runs == 5
        assert result.successful_runs == 5
        assert result.pass_rate == 1.0
        assert result.pass_gate_rate == 1.0

    def test_mixed_runs(self):
        """Test with mix of success and failure."""
        runs = [
            RunMetrics(
                repository="repo1",
                model="test-model",
                target_jdk=17,
                success=True,
                coverage_preserved=True,
                cost_usd=0.1,
            ),
            RunMetrics(
                repository="repo2",
                model="test-model",
                target_jdk=17,
                success=False,
                coverage_preserved=True,
                cost_usd=0.15,
            ),
            RunMetrics(
                repository="repo3",
                model="test-model",
                target_jdk=17,
                success=True,
                coverage_preserved=False,
                cost_usd=0.12,
            ),
        ]
        
        result = compute_aggregate_metrics(runs, "test-model", 17)
        
        assert result.total_runs == 3
        assert result.successful_runs == 2
        assert result.pass_rate == pytest.approx(0.6667, rel=0.01)
        # Only repo1 passes gate (success + coverage preserved)
        assert result.pass_gate_rate == pytest.approx(0.3333, rel=0.01)

    def test_cost_per_success(self):
        """Test cost_per_success calculation."""
        runs = [
            RunMetrics(
                repository="repo1",
                model="test-model",
                target_jdk=17,
                success=True,
                cost_usd=0.50,
            ),
            RunMetrics(
                repository="repo2",
                model="test-model",
                target_jdk=17,
                success=False,
                cost_usd=0.30,
            ),
        ]
        
        result = compute_aggregate_metrics(runs, "test-model", 17)
        
        # Total cost is 0.80, 1 success, so cost_per_success = 0.80
        assert result.cost_per_success == pytest.approx(0.80)

    def test_confidence_interval(self):
        """Test confidence interval calculation."""
        runs = [
            RunMetrics(
                repository=f"repo{i}",
                model="test-model",
                target_jdk=17,
                success=(i < 7),  # 7 successes out of 10
            )
            for i in range(10)
        ]
        
        result = compute_aggregate_metrics(runs, "test-model", 17)
        
        ci_low, ci_high = result.confidence_interval
        assert ci_low < result.pass_rate
        assert ci_high > result.pass_rate
        assert 0 <= ci_low <= 1
        assert 0 <= ci_high <= 1
