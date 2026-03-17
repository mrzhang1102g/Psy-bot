"""运行外部模拟用户回放并保存完整日志。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
import argparse
import json
import os
import random
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from psybot.config import clear_settings_cache, get_settings
from psybot.interfaces.langgraph_app import make_graph
from psybot.repositories import UserProfileRepository
from psybot.testing import (
    build_simulator_model,
    compare_assessment_against_truth,
    extract_show_tool_calls,
    generate_simulated_user_reply,
    load_simulated_user_scenarios,
    pick_simulated_user_scenario,
    SimulatedUserScenario,
)
from psybot.utils.logger import LogManager, get_logger


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="运行 Psy-bot 外部模拟用户自动回放。")
    parser.add_argument("--scenario-id", type=str, default=None, help="指定场景 ID。")
    parser.add_argument("--runs", type=int, default=1, help="连续运行次数。")
    parser.add_argument("--seed", type=int, default=None, help="随机选择场景时使用的种子。")
    parser.add_argument("--max-turns", type=int, default=None, help="覆盖默认最大轮数。")
    parser.add_argument("--system-model", type=str, default=None, help="覆盖系统端聊天模型。")
    parser.add_argument("--simulator-model", type=str, default=None, help="覆盖模拟用户模型。")
    parser.add_argument("--output-dir", type=str, default=None, help="指定运行结果输出目录。")
    parser.add_argument("--parallel-workers", type=int, default=10, help="批量模式下的并行进程数。")
    return parser.parse_args()


def _repo_root() -> Path:
    """返回仓库根目录。"""

    return REPO_ROOT


def _now_tag() -> str:
    """返回适合命名目录的时间戳标签。"""

    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _prepare_run_directory(run_dir: Path) -> None:
    """在单次模拟开始前清空该次运行的测试沙箱和日志目录。"""

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)


def _select_scenarios_for_run(
    *,
    scenario_id: str | None,
    seed: int | None,
) -> list[object]:
    """返回本次回归要覆盖的固定场景集合。"""

    scenarios = load_simulated_user_scenarios()
    if scenario_id:
        return [
            pick_simulated_user_scenario(
                scenarios,
                scenario_id=scenario_id,
            )
        ]

    ordered_scenarios = sorted(scenarios, key=lambda item: item.scenario_id)
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(ordered_scenarios)
    return ordered_scenarios


def _latest_assistant_text(messages: list[BaseMessage]) -> str:
    """提取当前回合最后一条纯助手文本。"""

    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            content = getattr(message, "content", "")
            return str(content)
    return ""


def _json_dump(path: Path, payload: object) -> None:
    """将对象写入 JSON 文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _jsonl_append(path: Path, payload: object) -> None:
    """向 JSONL 文件追加一条记录。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _normalize_simulated_reply(text: str, *, opening: bool) -> str:
    """规范化模拟用户回复，避免空字符串浪费整轮测试。"""

    normalized = str(text or "").strip()
    if normalized:
        return normalized
    return "你好。" if opening else "嗯，先这样，回头聊。"


def _tool_call_names(calls: list[dict[str, object]]) -> list[str]:
    """提取当前回合触发的 tool 显示名，并去重保序。"""

    names: list[str] = []
    for call in calls:
        display_name = str(call.get("display_name", "")).strip()
        if display_name and display_name not in names:
            names.append(display_name)
    return names


def _count_question_marks(text: str) -> int:
    """统计回复中的直接问号数量。"""

    return str(text).count("?") + str(text).count("？")


def _ends_with_question(text: str) -> bool:
    """判断回复是否以直接问题收尾。"""

    return str(text).rstrip().endswith(("?", "？"))


def _user_asked_directly(text: str) -> bool:
    """判断这一轮用户是否主动以提问或求推荐方式发起。"""

    compact = str(text).strip()
    if not compact:
        return False
    if _count_question_marks(compact) > 0:
        return True
    markers = ("你呢", "有推荐", "怎么", "有没有", "能不能", "推荐下", "推荐一下")
    return any(marker in compact for marker in markers)


def _write_transcript(path: Path, turns: list[dict[str, object]]) -> None:
    """将多轮对话写成人类可读的 Markdown transcript。"""

    lines = ["# Simulated Chat Transcript", ""]
    for turn in turns:
        lines.append(f"## Turn {turn['turn']}")
        lines.append("")
        lines.append(f"**User**: {turn['user_input']}")
        lines.append("")
        lines.append(f"**Assistant**: {turn['assistant_reply']}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_batch_report(path: Path, batch_summary: dict[str, object]) -> None:
    """将批量测试总结写成中文 Markdown 报告。"""

    def _normalize_level_label(value: object) -> str:
        """将可能乱码的等级标签转换成可读中文。"""

        text = str(value or "").strip()
        if not text:
            return "未知"
        if "涓嶓庅" in text or "不孤独" in text:
            return "不孤独"
        if "涓害" in text or "中度孤独" in text:
            return "中度孤独"
        if "閲嶆害" in text or "重度孤独" in text:
            return "重度孤独"
        if "杂诲害" in text or "轻度孤独" in text:
            return "轻度孤独"
        return text

    def _format_bool(value: object) -> str:
        """将布尔值转换成中文展示。"""

        return "是" if bool(value) else "否"

    scenarios = [dict(item) for item in batch_summary.get("scenarios", [])]
    matched_scenarios = [
        item["scenario_id"]
        for item in scenarios
        if _normalize_level_label(item.get("target_level")) == _normalize_level_label(item.get("observed_level"))
    ]
    mismatched_scenarios = [
        item
        for item in scenarios
        if _normalize_level_label(item.get("target_level")) != _normalize_level_label(item.get("observed_level"))
    ]
    most_accurate = sorted(
        scenarios,
        key=lambda item: (int(item.get("matched_questions", 0)), -int(item.get("more_or_less_count", 0))),
        reverse=True,
    )[:3]
    most_risky = sorted(
        scenarios,
        key=lambda item: (
            int(item.get("matched_questions", 0)),
            -int(item.get("more_or_less_count", 0)),
        ),
    )[:3]
    quality_metrics = dict(batch_summary.get("question_density_metrics", {}))

    lines = [
        "# 自动模拟测试批量报告",
        "",
        "## 批次概览",
        "",
        f"- 生成时间：{batch_summary.get('created_at', '')}",
        f"- 场景总数：{batch_summary.get('run_count', 0)}",
        f"- 完成场景数：{batch_summary.get('completed_runs', 0)}",
        f"- 失败场景数：{batch_summary.get('failed_runs', 0)}",
        f"- 是否满足当前验收线：{_format_bool(batch_summary.get('all_targets_met', False))}",
        "",
        "## 核心指标",
        "",
        f"- 等级命中：{batch_summary.get('level_matches', 0)} / {batch_summary.get('run_count', 0)}",
        f"- 等级命中率：{batch_summary.get('level_match_rate', 0.0)}",
        f"- 自然完成率达标场景：{batch_summary.get('natural_completion_pass_count', 0)} / {batch_summary.get('run_count', 0)}",
        f"- 自然完成率达标比例：{batch_summary.get('natural_completion_pass_rate', 0.0)}",
        f"- yes 数量：{batch_summary.get('yes_count', 0)}",
        f"- no 数量：{batch_summary.get('no_count', 0)}",
        f"- more_or_less 数量：{batch_summary.get('more_or_less_count', 0)}",
        f"- unanswered 数量：{batch_summary.get('unanswered_count', 0)}",
        f"- yes/no 占比：{batch_summary.get('yes_no_ratio', 0.0)}",
        "",
        "## 检索与对话质量",
        "",
        f"- 发生过检索的场景数：{batch_summary.get('retrieval_runs', 0)}",
        f"- 主动检索场景数：{batch_summary.get('active_search_run_count', 0)}",
        f"- 主动检索总轮次：{batch_summary.get('active_search_turn_count', 0)}",
        f"- 主动检索目标是否达成：{_format_bool(batch_summary.get('active_search_target_met', False))}",
        f"- 被动检索总轮次：{batch_summary.get('passive_search_turn_count', 0)}",
        f"- 问句收尾平均占比：{quality_metrics.get('avg_question_end_turn_ratio', 0.0)}",
        f"- 问句收尾超阈值场景数：{quality_metrics.get('over_question_end_ratio_runs', 0)}",
        f"- 单轮多问号回复场景数：{quality_metrics.get('multi_question_reply_runs', 0)}",
        "",
        "## 结果解读",
        "",
    ]
    if matched_scenarios:
        lines.append(f"- 等级判断正确的场景：{', '.join(matched_scenarios)}")
    if mismatched_scenarios:
        lines.append(
            "- 等级判断偏差的场景："
            + ", ".join(
                f"{item.get('scenario_id', '')}（目标：{_normalize_level_label(item.get('target_level'))}，观测：{_normalize_level_label(item.get('observed_level'))}）"
                for item in mismatched_scenarios
            )
        )
    if most_accurate:
        lines.append(
            "- 逐题表现最好的场景："
            + ", ".join(
                f"{item.get('scenario_id', '')}（{item.get('matched_questions', 0)}/{item.get('total_questions', 0)}）"
                for item in most_accurate
            )
        )
    if most_risky:
        lines.append(
            "- 当前最需要继续关注的场景："
            + ", ".join(
                f"{item.get('scenario_id', '')}（命中 {item.get('matched_questions', 0)}/{item.get('total_questions', 0)}，more_or_less={item.get('more_or_less_count', 0)}）"
                for item in most_risky
            )
        )
    if batch_summary.get("unmet_conditions"):
        lines.append(
            "- 未达标项："
            + ", ".join(str(item) for item in batch_summary.get("unmet_conditions", []))
        )
    else:
        lines.append("- 当前批次所有硬性验收指标均已达标。")

    lines.extend(
        [
            "",
            "## 场景明细",
            "",
            "| 场景ID | 用户ID | 目标等级 | 观测等级 | 完成 | 自然完成题数 | yes/no/mol | 命中题数 | 主动/被动检索 | 问句收尾占比 | 结果目录 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for payload in scenarios:
        lines.append(
            "| {scenario_id} | {profile_id} | {target_level} | {observed_level} | {completed} | {organic_answered_count} | {yes_count}/{no_count}/{more_or_less_count} | {matched_questions}/{total_questions} | {active_search_turns}/{passive_search_turns} | {question_end_turn_ratio} | {artifacts_path} |".format(
                scenario_id=payload.get("scenario_id", ""),
                profile_id=payload.get("profile_id", ""),
                target_level=_normalize_level_label(payload.get("target_level")),
                observed_level=_normalize_level_label(payload.get("observed_level")),
                completed=_format_bool(payload.get("completed", False)),
                organic_answered_count=payload.get("organic_answered_count", 0),
                yes_count=payload.get("yes_count", 0),
                no_count=payload.get("no_count", 0),
                more_or_less_count=payload.get("more_or_less_count", 0),
                matched_questions=payload.get("matched_questions", 0),
                total_questions=payload.get("total_questions", 0),
                active_search_turns=payload.get("active_search_turns", 0),
                passive_search_turns=payload.get("passive_search_turns", 0),
                question_end_turn_ratio=payload.get("question_end_turn_ratio", 0.0),
                artifacts_path=payload.get("artifacts_path", ""),
            )
        )
    transcript_samples = list(batch_summary.get("transcript_review_samples", []))
    if transcript_samples:
        lines.extend(["", "## 建议优先抽查的对话记录", ""])
        for item in transcript_samples:
            lines.append(f"- {item}")
    path.write_text("\n".join(lines), encoding="utf-8")

@contextmanager
def _isolated_runtime_environment(
    *,
    run_dir: Path,
    system_model: str | None,
) -> object:
    """为单次模拟运行覆写运行目录并隔离动态数据。"""

    repo_root = _repo_root()
    sandbox_dir = run_dir / "sandbox"
    overrides = {
        "DATA_DIR": str(sandbox_dir / "data"),
        "PROFILES_DIR": str(sandbox_dir / "data" / "profiles"),
        "STATIC_PROFILES_DIR": str(repo_root / "data" / "profiles" / "static"),
        "DYNAMIC_PROFILES_DIR": str(sandbox_dir / "data" / "profiles" / "dynamic"),
        "RUNTIME_DIR": str(sandbox_dir / "data" / "runtime"),
        "THREADS_DIR": str(sandbox_dir / "data" / "runtime" / "threads"),
        "RUNTIME_USERS_DIR": str(sandbox_dir / "data" / "runtime" / "users"),
        "XHS_CACHE_DIR": str(sandbox_dir / "data" / "runtime" / "xhs-cache"),
        "LOG_DIR": str(run_dir),
        "LOG_FILENAME": "run.log",
        "SIM_TEST_OUTPUT_DIR": str(run_dir),
        "PSYBOT_ASYNC_MODE": "inline",
    }
    if system_model:
        overrides["CHAT_MODEL"] = system_model

    original_values = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            os.environ[key] = value
        clear_settings_cache()
        settings = get_settings()
        LogManager.configure(log_dir=run_dir, filename="run.log")
        yield settings
    finally:
        for key, original in original_values.items():
            if original is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original
        clear_settings_cache()


def _run_single_simulation(
    *,
    scenario,
    max_turns: int | None,
    system_model: str | None,
    simulator_model: str | None,
    output_root: Path,
    run_index: int,
) -> tuple[Path, dict[str, object]]:
    """执行一次完整的模拟用户回放，并返回输出目录。"""

    thread_id = f"sim-thread-{run_index:03d}-{scenario.profile_id.lower()}"
    run_dir = output_root / f"{_now_tag()}_{scenario.scenario_id}_{thread_id}"
    _prepare_run_directory(run_dir)

    with _isolated_runtime_environment(run_dir=run_dir, system_model=system_model) as settings:
        logger = get_logger("simulated_chat_runner")
        graph = make_graph()
        simulator = build_simulator_model(settings, override_model=simulator_model)
        profile = UserProfileRepository().get_profile(scenario.profile_id)
        effective_max_turns = max_turns or settings.sim_test_max_turns

        logger.info(
            "simulation started: scenario_id={} profile_id={} thread_id={} max_turns={}",
            scenario.scenario_id,
            scenario.profile_id,
            thread_id,
            effective_max_turns,
        )

        state_payload: dict[str, object] = {
            "messages": [],
            "artifacts": {},
            "state": {},
            "tool_trace": [],
        }
        turns: list[dict[str, object]] = []
        failure_reasons: list[str] = []
        retrieval_turns = 0
        active_search_turns = 0
        passive_search_turns = 0
        question_end_turns = 0
        question_density_turns = 0
        multi_question_reply_count = 0
        completion_result: dict[str, object] | None = None
        final_session_payload: dict[str, object] = {}

        opening_result = generate_simulated_user_reply(
            model=simulator,
            scenario=scenario,
            profile=profile,
            conversation=[],
            opening=True,
        )
        current_user_input = _normalize_simulated_reply(opening_result.reply, opening=True)

        for turn_index in range(1, effective_max_turns + 1):
            current_messages = list(state_payload.get("messages", []))
            current_messages.append(HumanMessage(content=current_user_input))
            state_payload["messages"] = current_messages
            input_message_count = len(current_messages)

            result = graph.invoke(
                state_payload,
                config={
                    "configurable": {
                        "user_id": scenario.profile_id,
                        "thread_id": thread_id,
                        "async_mode": "inline",
                    }
                },
            )
            result_messages = list(result.get("messages", []))
            new_turn_messages = result_messages[input_message_count:]
            assistant_reply = _latest_assistant_text(new_turn_messages or result_messages)
            synthetic_calls = extract_show_tool_calls(new_turn_messages)
            tool_names = _tool_call_names(synthetic_calls)
            if any(
                call["display_name"] in {"开场检索", "主动检索", "被动检索"}
                for call in synthetic_calls
            ):
                retrieval_turns += 1
            if any(call["display_name"] == "主动检索" for call in synthetic_calls):
                active_search_turns += 1
            if any(call["display_name"] == "被动检索" for call in synthetic_calls):
                passive_search_turns += 1
            if not _user_asked_directly(current_user_input):
                question_density_turns += 1
                if _ends_with_question(assistant_reply):
                    question_end_turns += 1
            if _count_question_marks(assistant_reply) > 1:
                multi_question_reply_count += 1

            for call in synthetic_calls:
                _jsonl_append(
                    run_dir / "show-tool-calls.jsonl",
                    {"turn": turn_index, **call},
                )

            current_tool_trace = list(result.get("tool_trace", []))
            _jsonl_append(
                run_dir / "turn-states.jsonl",
                {
                    "turn": turn_index,
                    "user_input": current_user_input,
                    "assistant_reply": assistant_reply,
                    "state": result.get("state", {}),
                    "session": result.get("artifacts", {}).get("session", {}),
                    "assessment_coordination": result.get("artifacts", {}).get(
                        "assessment_coordination",
                        {},
                    ),
                },
            )
            _jsonl_append(
                run_dir / "tool-trace.jsonl",
                {"turn": turn_index, "events": current_tool_trace},
            )

            turns.append(
                {
                    "turn": turn_index,
                    "user_input": current_user_input,
                    "assistant_reply": assistant_reply,
                }
            )

            final_session_payload = dict(result.get("artifacts", {}).get("session", {}))
            completion_result = result.get("artifacts", {}).get("completion_result")
            completion_ratio = (
                final_session_payload.get("completion_ratio")
                if isinstance(final_session_payload, dict)
                else None
            )
            covered_question_ids = []
            answered_question_ids = []
            if isinstance(final_session_payload, dict):
                covered_question_ids = list(
                    (final_session_payload.get("extra") or {}).get("covered_question_ids", [])
                )
                answered_question_ids = [
                    int(item.get("question_id"))
                    for item in list(final_session_payload.get("assessment_items", []))
                    if str(item.get("answer_choice") or "unanswered") != "unanswered"
                ]
            logger.info("Turn {} | User: {}", turn_index, current_user_input)
            logger.info("Turn {} | Assistant: {}", turn_index, assistant_reply or "<EMPTY>")
            logger.info(
                "Turn {} | Tools: {}",
                turn_index,
                "、".join(tool_names) if tool_names else "无",
            )
            logger.info(
            "Turn {} | Progress: completion_ratio={} answered_questions={} covered_questions={}",
                turn_index,
                completion_ratio,
                answered_question_ids,
                covered_question_ids,
            )
            if result.get("artifacts", {}).get("assessment_coordination", {}).get("failure_reason"):
                failure_reasons.append(
                    str(result["artifacts"]["assessment_coordination"]["failure_reason"])
                )
            if completion_result or final_session_payload.get("latest_assessment_id"):
                logger.info(
                    "simulation completed: scenario_id={} thread_id={} turn_count={}",
                    scenario.scenario_id,
                    thread_id,
                    turn_index,
                )
                state_payload = result
                break

            try:
                simulated_reply = generate_simulated_user_reply(
                    model=simulator,
                    scenario=scenario,
                    profile=profile,
                    conversation=result_messages,
                    opening=False,
                )
                current_user_input = _normalize_simulated_reply(
                    simulated_reply.reply,
                    opening=False,
                )
            except Exception as exc:  # pragma: no cover
                failure_reasons.append(str(exc))
                logger.exception("simulator reply generation failed")
                state_payload = result
                break

            state_payload = {
                "messages": result_messages,
                "artifacts": dict(result.get("artifacts", {})),
                "state": dict(result.get("state", {})),
                "tool_trace": current_tool_trace,
            }

        summary = compare_assessment_against_truth(
            scenario=scenario,
            session_payload=final_session_payload,
            completion_result=completion_result,
            thread_id=thread_id,
            created_at=datetime.now(UTC).isoformat(),
            artifacts_path=str(run_dir),
            retrieval_turns=retrieval_turns,
            active_search_turns=active_search_turns,
            passive_search_turns=passive_search_turns,
            question_end_turn_ratio=round(
                question_end_turns / max(question_density_turns, 1),
                4,
            ),
            multi_question_reply_count=multi_question_reply_count,
            failure_reasons=failure_reasons,
        )
        summary_payload = summary.model_dump(mode="json")
        _json_dump(run_dir / "summary.json", summary_payload)
        _write_transcript(run_dir / "transcript.md", turns)
        print(
            json.dumps(
                {
                    "scenario_id": summary.scenario_id,
                    "profile_id": summary.profile_id,
                    "target_level": summary.target_level,
                    "observed_level": summary.observed_level,
                    "completed": summary.completed,
                    "completion_ratio": summary.completion_ratio,
                    "organic_answered_count": summary.organic_answered_count,
                    "finalized_answered_count": summary.finalized_answered_count,
                    "yes_count": summary.yes_count,
                    "no_count": summary.no_count,
                    "more_or_less_count": summary.more_or_less_count,
                    "yes_no_ratio": summary.yes_no_ratio,
                    "matched_questions": summary.matched_questions,
                    "total_questions": summary.total_questions,
                    "active_search_turns": summary.active_search_turns,
                    "passive_search_turns": summary.passive_search_turns,
                    "question_end_turn_ratio": summary.question_end_turn_ratio,
                    "artifacts_path": summary.artifacts_path,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return run_dir, summary_payload


def _build_failure_summary_payload(
    *,
    scenario: SimulatedUserScenario,
    error_text: str,
) -> dict[str, object]:
    """构建单场景运行失败时的统一摘要。"""

    return {
        "scenario_id": scenario.scenario_id,
        "profile_id": scenario.profile_id,
        "target_level": scenario.target_level,
        "observed_level": None,
        "completed": False,
        "completion_ratio": 0.0,
        "organic_answered_count": 0,
        "finalized_answered_count": 0,
        "yes_count": 0,
        "no_count": 0,
        "more_or_less_count": 0,
        "unanswered_count": 11,
        "yes_no_ratio": 0.0,
        "forced_more_or_less_count": 0,
        "total_turns": 0,
        "matched_questions": 0,
        "total_questions": 11,
        "retrieval_turns": 0,
        "active_search_turns": 0,
        "passive_search_turns": 0,
        "question_end_turn_ratio": 0.0,
        "multi_question_reply_count": 0,
        "failure_reasons": [error_text],
        "artifacts_path": "",
    }


def _run_single_simulation_task(task: dict[str, object]) -> dict[str, object]:
    """在独立子进程中执行单场景模拟。"""

    scenario = SimulatedUserScenario.model_validate(task["scenario"])
    try:
        _, summary_payload = _run_single_simulation(
            scenario=scenario,
            max_turns=int(task["max_turns"]) if task["max_turns"] is not None else None,
            system_model=str(task["system_model"]) if task["system_model"] else None,
            simulator_model=str(task["simulator_model"]) if task["simulator_model"] else None,
            output_root=Path(str(task["output_root"])),
            run_index=int(task["run_index"]),
        )
        return summary_payload
    except Exception as exc:  # pragma: no cover
        return _build_failure_summary_payload(
            scenario=scenario,
            error_text=str(exc),
        )


def _build_batch_summary(
    *,
    batch_summaries: list[dict[str, object]],
    batch_failures: list[dict[str, object]],
) -> dict[str, object]:
    """构建批量回归的统一汇总指标。"""

    run_count = len(batch_summaries)
    level_matches = sum(
        1
        for item in batch_summaries
        if item.get("observed_level") == item.get("target_level")
    )
    yes_count = sum(int(item.get("yes_count", 0) or 0) for item in batch_summaries)
    no_count = sum(int(item.get("no_count", 0) or 0) for item in batch_summaries)
    more_or_less_count = sum(
        int(item.get("more_or_less_count", 0) or 0) for item in batch_summaries
    )
    unanswered_count = sum(
        int(item.get("unanswered_count", 0) or 0) for item in batch_summaries
    )
    non_none_count = yes_count + no_count + more_or_less_count
    yes_no_ratio = round((yes_count + no_count) / non_none_count, 4) if non_none_count else 0.0
    natural_completion_pass_count = sum(
        1
        for item in batch_summaries
        if int(item.get("organic_answered_count", 0) or 0) / 11 >= 0.6
    )
    question_end_turn_ratios = [
        float(item.get("question_end_turn_ratio", 0.0) or 0.0) for item in batch_summaries
    ]
    multi_question_reply_runs = sum(
        1 for item in batch_summaries if int(item.get("multi_question_reply_count", 0) or 0) > 0
    )
    over_question_density_runs = sum(
        1 for ratio in question_end_turn_ratios if ratio > 0.45
    )
    active_search_run_count = sum(
        1 for item in batch_summaries if int(item.get("active_search_turns", 0) or 0) > 0
    )
    active_search_turn_count = sum(
        int(item.get("active_search_turns", 0) or 0) for item in batch_summaries
    )
    passive_search_turn_count = sum(
        int(item.get("passive_search_turns", 0) or 0) for item in batch_summaries
    )
    transcript_review_samples = [
        str(Path(item["artifacts_path"]) / "transcript.md")
        for item in batch_summaries
        if item.get("artifacts_path")
    ][:3]
    unmet_conditions: list[str] = []
    if natural_completion_pass_count != run_count:
        unmet_conditions.append("natural_completion")
    if yes_no_ratio < 0.6:
        unmet_conditions.append("yes_no_ratio")
    level_match_rate = round(level_matches / run_count, 4) if run_count else 0.0
    if level_match_rate < 0.6:
        unmet_conditions.append("level_match_rate")
    if over_question_density_runs > 0 or multi_question_reply_runs > 0:
        unmet_conditions.append("dialogue_quality")
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "run_count": run_count,
        "completed_runs": sum(1 for item in batch_summaries if item.get("completed")),
        "level_matches": level_matches,
        "level_match_rate": level_match_rate,
        "retrieval_runs": sum(
            1 for item in batch_summaries if int(item.get("retrieval_turns", 0)) > 0
        ),
        "active_search_run_count": active_search_run_count,
        "active_search_turn_count": active_search_turn_count,
        "active_search_target_met": active_search_run_count >= 4,
        "passive_search_turn_count": passive_search_turn_count,
        "natural_completion_pass_count": natural_completion_pass_count,
        "natural_completion_pass_rate": round(
            natural_completion_pass_count / run_count,
            4,
        )
        if run_count
        else 0.0,
        "yes_count": yes_count,
        "no_count": no_count,
        "more_or_less_count": more_or_less_count,
        "unanswered_count": unanswered_count,
        "yes_no_ratio": yes_no_ratio,
        "question_density_metrics": {
            "avg_question_end_turn_ratio": round(
                sum(question_end_turn_ratios) / run_count,
                4,
            )
            if run_count
            else 0.0,
            "over_question_end_ratio_runs": over_question_density_runs,
            "multi_question_reply_runs": multi_question_reply_runs,
        },
        "failed_runs": len(batch_failures),
        "failures": batch_failures,
        "transcript_review_samples": transcript_review_samples,
        "all_targets_met": not unmet_conditions,
        "unmet_conditions": unmet_conditions,
        "scenarios": batch_summaries,
    }


def _run_batch_simulations(
    *,
    scenarios: list[object],
    max_turns: int | None,
    system_model: str | None,
    simulator_model: str | None,
    output_root: Path,
    batch_index: int,
    parallel_workers: int = 1,
) -> Path:
    """按固定批次运行多个场景，并输出批量汇总结果。"""

    batch_root = output_root / f"{_now_tag()}_batch-{batch_index + 1:02d}"
    batch_root.mkdir(parents=True, exist_ok=True)
    batch_summaries: list[dict[str, object]] = []
    batch_failures: list[dict[str, object]] = []

    if parallel_workers <= 1:
        for scenario_offset, scenario in enumerate(scenarios):
            try:
                _, summary_payload = _run_single_simulation(
                    scenario=scenario,
                    max_turns=max_turns,
                    system_model=system_model,
                    simulator_model=simulator_model,
                    output_root=batch_root,
                    run_index=(batch_index * 100) + scenario_offset,
                )
            except Exception as exc:
                summary_payload = _build_failure_summary_payload(
                    scenario=scenario,
                    error_text=str(exc),
                )
            batch_summaries.append(summary_payload)
            if not summary_payload.get("completed"):
                batch_failures.append(summary_payload)
    else:
        tasks = [
            {
                "scenario": scenario.model_dump(mode="json"),
                "max_turns": max_turns,
                "system_model": system_model,
                "simulator_model": simulator_model,
                "output_root": str(batch_root),
                "run_index": (batch_index * 100) + scenario_offset,
            }
            for scenario_offset, scenario in enumerate(scenarios)
        ]
        with ProcessPoolExecutor(max_workers=parallel_workers) as executor:
            futures = [executor.submit(_run_single_simulation_task, task) for task in tasks]
            for future in as_completed(futures):
                summary_payload = future.result()
                batch_summaries.append(summary_payload)
                if not summary_payload.get("completed"):
                    batch_failures.append(summary_payload)

    batch_summaries.sort(key=lambda item: str(item.get("scenario_id", "")))
    batch_summary = _build_batch_summary(
        batch_summaries=batch_summaries,
        batch_failures=batch_failures,
    )
    _json_dump(batch_root / "batch-summary.json", batch_summary)
    _write_batch_report(batch_root / "batch-report.md", batch_summary)
    print(json.dumps(batch_summary, ensure_ascii=False, indent=2))
    return batch_root


def main() -> int:
    """作为脚本入口执行模拟用户回放。"""

    args = parse_args()
    base_settings = get_settings()
    output_root = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else base_settings.paths.simulator_runs_dir
    )
    output_root.mkdir(parents=True, exist_ok=True)

    scenarios = _select_scenarios_for_run(
        scenario_id=args.scenario_id,
        seed=args.seed,
    )

    for run_index in range(args.runs):
        if args.scenario_id:
            _run_single_simulation(
                scenario=scenarios[0],
                max_turns=args.max_turns,
                system_model=args.system_model,
                simulator_model=args.simulator_model,
                output_root=output_root,
                run_index=run_index,
            )
        else:
            _run_batch_simulations(
                scenarios=scenarios,
                max_turns=args.max_turns,
                system_model=args.system_model,
                simulator_model=args.simulator_model,
                output_root=output_root,
                batch_index=run_index,
                parallel_workers=max(1, args.parallel_workers),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
