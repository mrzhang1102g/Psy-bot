"""模拟批量回归执行器测试。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_runner_module():
    """加载批量模拟脚本模块。"""

    script_path = Path(__file__).resolve().parents[3] / "scripts" / "run_simulated_chat.py"
    spec = importlib.util.spec_from_file_location("run_simulated_chat", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_run_batch_simulations_records_failures_without_stopping(
    tmp_path: Path,
    monkeypatch,
):
    """单个场景失败时，批量回归应继续并写出失败汇总。"""

    runner_module = _load_runner_module()
    scenarios = runner_module._select_scenarios_for_run(
        scenario_id=None,
        seed=None,
    )[:2]

    def _fake_run_single_simulation(**kwargs):
        """模拟第一条成功、第二条失败的单场景执行。"""

        scenario = kwargs["scenario"]
        if scenario.scenario_id == scenarios[1].scenario_id:
            raise RuntimeError("simulated failure")
        return (
            tmp_path / scenario.scenario_id,
            {
                "scenario_id": scenario.scenario_id,
                "profile_id": scenario.profile_id,
                "target_level": scenario.target_level,
                "observed_level": scenario.target_level,
                "completed": True,
                "completion_ratio": 1.0,
                "organic_answered_count": 7,
                "finalized_answered_count": 11,
                "yes_count": 5,
                "no_count": 3,
                "more_or_less_count": 3,
                "unanswered_count": 0,
                "yes_no_ratio": 0.7273,
                "forced_more_or_less_count": 1,
                "total_turns": 12,
                "matched_questions": 8,
                "total_questions": 11,
                "retrieval_turns": 2,
                "active_search_turns": 1,
                "passive_search_turns": 1,
                "question_end_turn_ratio": 0.25,
                "multi_question_reply_count": 0,
                "failure_reasons": [],
                "artifacts_path": str(tmp_path / scenario.scenario_id),
            },
        )

    monkeypatch.setattr(
        runner_module,
        "_run_single_simulation",
        _fake_run_single_simulation,
    )

    batch_root = runner_module._run_batch_simulations(
        scenarios=scenarios,
        max_turns=20,
        system_model=None,
        simulator_model=None,
        output_root=tmp_path,
        batch_index=0,
    )

    batch_summary = json.loads(
        (batch_root / "batch-summary.json").read_text(encoding="utf-8")
    )

    assert batch_summary["run_count"] == 2
    assert batch_summary["failed_runs"] == 1
    assert batch_summary["completed_runs"] == 1
    assert batch_summary["failures"][0]["scenario_id"] == scenarios[1].scenario_id


def test_build_batch_summary_computes_stop_metrics():
    """批量汇总会输出停机所需的 yes/no 比例与等级命中率。"""

    runner_module = _load_runner_module()

    batch_summary = runner_module._build_batch_summary(
        batch_summaries=[
            {
                "scenario_id": "s1",
                "profile_id": "U001",
                "target_level": "中度孤独",
                "observed_level": "中度孤独",
                "completed": True,
                "organic_answered_count": 7,
                "yes_count": 4,
                "no_count": 3,
                "more_or_less_count": 4,
                "unanswered_count": 0,
                "active_search_turns": 1,
                "passive_search_turns": 1,
                "retrieval_turns": 2,
                "question_end_turn_ratio": 0.2,
                "multi_question_reply_count": 0,
                "artifacts_path": "D:/tmp/a",
            },
            {
                "scenario_id": "s2",
                "profile_id": "U002",
                "target_level": "不孤独",
                "observed_level": "不孤独",
                "completed": True,
                "organic_answered_count": 8,
                "yes_count": 2,
                "no_count": 5,
                "more_or_less_count": 4,
                "unanswered_count": 0,
                "active_search_turns": 0,
                "passive_search_turns": 1,
                "retrieval_turns": 1,
                "question_end_turn_ratio": 0.3,
                "multi_question_reply_count": 0,
                "artifacts_path": "D:/tmp/b",
            },
        ],
        batch_failures=[],
    )

    assert batch_summary["level_match_rate"] == 1.0
    assert batch_summary["natural_completion_pass_rate"] == 1.0
    assert batch_summary["yes_no_ratio"] == 0.6364
    assert batch_summary["active_search_run_count"] == 1
    assert batch_summary["active_search_target_met"] is False
    assert batch_summary["all_targets_met"] is True
