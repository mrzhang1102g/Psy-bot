"""日志模块的单元测试。"""

from psybot.config.settings import load_settings
from psybot.utils.logger import LogManager, get_logger


def test_load_settings_includes_log_defaults():
    """验证默认配置中包含预期的日志设置。"""

    settings = load_settings()

    assert settings.log.level == "INFO"
    assert settings.log.directory == settings.paths.runtime_dir / "logs"
    assert settings.log.filename == "psybot.log"


def test_load_settings_allows_log_overrides(tmp_path):
    """验证日志相关配置支持通过 `.env` 覆盖。"""

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LOG_LEVEL=debug",
                "LOG_DIR=custom-logs",
                "LOG_FILENAME=app.log",
                "LOG_SERIALIZE=true",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert settings.log.level == "DEBUG"
    assert settings.log.directory == settings.paths.root_dir / "custom-logs"
    assert settings.log.filename == "app.log"
    assert settings.log.serialize is True


def test_log_manager_writes_to_target_file(tmp_path):
    """验证日志管理器能够将日志写入目标文件。"""

    logger = LogManager.configure(log_dir=tmp_path, filename="test.log")

    logger_instance = get_logger("unit-test")
    logger_instance.info("hello logger")
    logger.complete()

    content = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert "hello logger" in content
    assert "unit-test" in content
