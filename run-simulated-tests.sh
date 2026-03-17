#!/usr/bin/env bash
# 自动模拟测试启动脚本。
# 用途：
# 1. 在本地统一设置 UTF-8 环境，避免中文输出乱码。
# 2. 封装单场景测试与 10 档案批量测试命令。
# 3. 将常用参数集中在一个脚本里，减少手工输错的概率。

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUNS="${RUNS:-1}"
MAX_TURNS="${MAX_TURNS:-20}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-10}"
SEED="${SEED:-}"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

print_usage() {
  cat <<'EOF'
用法：
  ./run-simulated-tests.sh batch
  ./run-simulated-tests.sh single <scenario_id>

说明：
  batch
    运行全部测试场景。默认并行数为 10。

  single <scenario_id>
    只运行一个指定场景，例如：
    ./run-simulated-tests.sh single u005_busy_but_grounded

可选环境变量：
  PYTHON_BIN         Python 可执行文件，默认 python
  RUNS               连续运行次数，默认 1
  MAX_TURNS          每次测试最大轮数，默认 20
  PARALLEL_WORKERS   批量模式并行进程数，默认 10
  SEED               可选随机种子，例如 42

示例：
  ./run-simulated-tests.sh batch
  PARALLEL_WORKERS=4 ./run-simulated-tests.sh batch
  ./run-simulated-tests.sh single u008_tired_single_parent
EOF
}

run_batch() {
  local -a cmd=(
    "$PYTHON_BIN"
    "scripts/run_simulated_chat.py"
    "--runs" "$RUNS"
    "--max-turns" "$MAX_TURNS"
    "--parallel-workers" "$PARALLEL_WORKERS"
  )

  if [[ -n "$SEED" ]]; then
    cmd+=("--seed" "$SEED")
  fi

  echo "[batch] repo=${REPO_ROOT}"
  echo "[batch] runs=${RUNS} max_turns=${MAX_TURNS} parallel_workers=${PARALLEL_WORKERS}"
  if [[ -n "$SEED" ]]; then
    echo "[batch] seed=${SEED}"
  fi

  (
    cd "$REPO_ROOT"
    "${cmd[@]}"
  )
}

run_single() {
  local scenario_id="${1:-}"
  if [[ -z "$scenario_id" ]]; then
    echo "缺少 scenario_id。"
    print_usage
    exit 1
  fi

  local -a cmd=(
    "$PYTHON_BIN"
    "scripts/run_simulated_chat.py"
    "--scenario-id" "$scenario_id"
    "--runs" "$RUNS"
    "--max-turns" "$MAX_TURNS"
  )

  if [[ -n "$SEED" ]]; then
    cmd+=("--seed" "$SEED")
  fi

  echo "[single] repo=${REPO_ROOT}"
  echo "[single] scenario=${scenario_id} runs=${RUNS} max_turns=${MAX_TURNS}"
  if [[ -n "$SEED" ]]; then
    echo "[single] seed=${SEED}"
  fi

  (
    cd "$REPO_ROOT"
    "${cmd[@]}"
  )
}

main() {
  local mode="${1:-}"
  case "$mode" in
    batch)
      run_batch
      ;;
    single)
      run_single "${2:-}"
      ;;
    ""|-h|--help|help)
      print_usage
      ;;
    *)
      echo "未知模式：$mode"
      print_usage
      exit 1
      ;;
  esac
}

main "$@"
