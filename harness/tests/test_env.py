import os
import subprocess
import sys
from pathlib import Path

import pytest

from harness import config
from judge import answer_judge as aj

ROOT = Path(__file__).resolve().parents[2]
ENV_KEYS = ("JUDGE_BACKEND", "FINSEARCH_DATASET_REPO", "FINSEARCH_SINGLE_MODEL", "FINSEARCH_MULTI_MODEL")


def test_env_file_reaches_judge_and_config(tmp_path):
    (tmp_path / ".env").write_text("JUDGE_BACKEND=bedrock\n"
                                   "FINSEARCH_DATASET_REPO=org/data\n"
                                   "FINSEARCH_SINGLE_MODEL=model-a\n"
                                   "FINSEARCH_MULTI_MODEL=model-b\n")
    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = ("from harness import cli, config; from judge import answer_judge as aj; cli.main(['vendors']); "
            "print('RESULT', aj.judge_backend(), aj.needs_api_key(), config.dataset_repo(), "
            "config.class_models()['single'], config.class_models()['multi'])")
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                          capture_output=True, text=True, check=True)
    line = next(line for line in proc.stdout.splitlines() if line.startswith("RESULT "))
    assert line == "RESULT bedrock False org/data ('model-a', 'high') ('model-b', 'high')"


def test_judge_backend_is_read_on_each_call(monkeypatch):
    monkeypatch.setenv("JUDGE_BACKEND", "bedrock")
    assert aj.judge_backend() == "bedrock" and not aj.needs_api_key()
    monkeypatch.setenv("JUDGE_BACKEND", "other")
    with pytest.raises(RuntimeError, match="must be anthropic or bedrock"):
        aj.judge_client()


def test_config_env_overrides_are_read_on_call(monkeypatch):
    monkeypatch.setenv("FINSEARCH_DATASET_REPO", "org/data")
    monkeypatch.setenv("FINSEARCH_SINGLE_MODEL", "model-a")
    monkeypatch.setenv("FINSEARCH_MULTI_MODEL", "model-b")
    assert config.dataset_repo() == "org/data"
    setup = config.class_setup("search")
    assert setup["single"]["model"] == "model-a" and setup["multi"]["model"] == "model-b"
    assert setup["single"]["price_model"] == "gpt-6-luna"
