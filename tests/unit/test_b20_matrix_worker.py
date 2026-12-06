from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
from threading import Event
import sys

import pytest


@pytest.fixture
def worker():
    path = Path(__file__).resolve().parents[2] / "b20" / "matrix_worker.py"
    spec = importlib.util.spec_from_file_location("b20_matrix_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_workers_wait_for_one_case_writer(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "CACHE", tmp_path)
    entered = Event()
    second_started = Event()
    release = Event()
    calls = []

    def write_case(meta, dest):
        calls.append(meta["id"])
        entered.set()
        assert release.wait(timeout=5)
        dest.write_bytes(b"test data")

    def second_worker():
        second_started.set()
        return worker.ensure_case({"id": "storm"})

    monkeypatch.setattr(worker, "write_case", write_case)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker.ensure_case, {"id": "storm"})
        try:
            assert entered.wait(timeout=5)
            second = pool.submit(second_worker)
            assert second_started.wait(timeout=5)
            assert not second.done()
        finally:
            release.set()
        assert first.result(timeout=5) == second.result(timeout=5) == tmp_path / "storm"
    assert calls == ["storm"]


@pytest.mark.parametrize(("worker_error", "exit_code"), [(False, 0), (True, 1)])
def test_worker_exit_distinguishes_gate_rejection_from_io_error(
    worker, monkeypatch, capsys, worker_error, exit_code,
):
    def run_gate(*args):
        if worker_error:
            raise OSError("unreadable data")
        return {"gate_pass": False}

    monkeypatch.setattr(sys, "argv", [
        "matrix_worker.py", "--shard", "0", "--nshards", "1", "--gpu", "0",
        "--ngpu", "1", "--stages", "radiation", "--modes", "gate", "--seeds", "1",
    ])
    monkeypatch.setattr(worker, "CASES", [{"id": "storm"}])
    monkeypatch.setattr(worker, "load_check", lambda: None)
    monkeypatch.setattr(worker, "run_gate", run_gate)
    assert worker.main() == exit_code
    result = capsys.readouterr().out
    assert result.count("RESULT ") == 2
    assert f"errors={2 * exit_code}" in result
