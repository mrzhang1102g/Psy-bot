"""配置加载模块的单元测试。"""

from pathlib import Path

from psybot.config.settings import get_settings, load_settings


def test_load_settings_uses_repo_defaults():
    """验证默认配置会使用仓库内预设的目录与模型值。"""

    settings = load_settings()

    assert settings.paths.root_dir == Path(__file__).resolve().parents[3]
    assert settings.paths.data_dir == settings.paths.root_dir / "data"
    assert settings.paths.threads_dir == settings.paths.data_dir / "runtime" / "threads"
    assert settings.paths.runtime_users_dir == settings.paths.data_dir / "runtime" / "users"
    assert settings.paths.skills_dir == settings.paths.root_dir / "skills"
    assert settings.default_thread_id
    assert settings.assessment_max_turns == 20
    assert settings.assessment_same_question_max_attempts == 3
    assert settings.retrieval_cooldown_turns == 2
    assert settings.models.default_model


def test_load_settings_allows_env_file_overrides(tmp_path):
    """验证传入自定义 `.env` 文件后配置能够被覆盖。"""

    env_file = tmp_path / ".env"
    custom_data_dir = tmp_path / "custom-data"
    env_file.write_text(
        "\n".join(
            [
                "APP_ENV=test",
                "MODEL_NAME=test-model",
                f"DATA_DIR={custom_data_dir.as_posix()}",
                "ENABLE_MEMORY=false",
                "OPENAI_API_KEY=test-key",
                "COOKIES=test-cookie",
                "DEFAULT_THREAD_ID=thread-001",
                "ASSESSMENT_MAX_TURNS=25",
                "ASSESSMENT_SAME_QUESTION_MAX_ATTEMPTS=3",
                "RETRIEVAL_COOLDOWN_TURNS=4",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert settings.env == "test"
    assert settings.models.default_model == "test-model"
    assert settings.paths.data_dir == custom_data_dir
    assert settings.flags.enable_memory is False
    assert settings.api.openai_api_key == "test-key"
    assert settings.api.xhs_cookies == "test-cookie"
    assert settings.default_thread_id == "thread-001"
    assert settings.assessment_max_turns == 25
    assert settings.assessment_same_question_max_attempts == 3
    assert settings.retrieval_cooldown_turns == 4


def test_get_settings_is_cached():
    """验证默认配置获取函数会复用缓存实例。"""

    first = get_settings()
    second = get_settings()

    assert first is second
