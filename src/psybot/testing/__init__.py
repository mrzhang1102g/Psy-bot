"""模拟用户测试与自动回放工具导出入口。"""

from .simulator import (
    PersonaOverlay,
    QuestionMatchRecord,
    SimulatedUserScenario,
    SimulatedUserTurnResult,
    SimulationRunSummary,
    build_expected_assessment_result,
    build_simulator_model,
    compare_assessment_against_truth,
    extract_show_tool_calls,
    generate_simulated_user_reply,
    load_simulated_user_scenarios,
    pick_simulated_user_scenario,
)

__all__ = [
    "PersonaOverlay",
    "QuestionMatchRecord",
    "SimulatedUserScenario",
    "SimulatedUserTurnResult",
    "SimulationRunSummary",
    "build_expected_assessment_result",
    "build_simulator_model",
    "compare_assessment_against_truth",
    "extract_show_tool_calls",
    "generate_simulated_user_reply",
    "load_simulated_user_scenarios",
    "pick_simulated_user_scenario",
]
