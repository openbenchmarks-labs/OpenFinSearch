import threading
import time

from harness import latency, runner
from harness.agent import RunResult


def test_latency_pass_keeps_one_question_in_flight(tmp_path, monkeypatch):
    """Historical and multi-hop questions in one pass run one after another, never side by side."""
    lock, state = threading.Lock(), {"now": 0, "most": 0, "ran": 0}

    def fake_agent(question_id, question, *, vendor, config, **_kw):
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.02)
        with lock:
            state["now"] -= 1
            state["ran"] += 1
        run = RunResult(question_id, vendor, config, 2, 0, "m")
        run.finished = True
        return run

    monkeypatch.setattr(runner, "run_agent", fake_agent)
    monkeypatch.setattr(runner, "agent_client", lambda: None)
    monkeypatch.setattr(runner, "warm_up", lambda _vendors: None)
    questions = [{"id": f"{cls}{i}", "question": "q", "answer": "a", "search": cls,
                  "task": "historical-lookup" if cls == "single" else "multi-hop-lookup"}
                 for cls in ("single", "multi") for i in range(3)]
    latency.run_pass(questions, ["exa_lite"], out_dir=tmp_path, mode="search", today="2026-12-01", data_label="test")
    assert state["ran"] == 6
    assert state["most"] == 1
