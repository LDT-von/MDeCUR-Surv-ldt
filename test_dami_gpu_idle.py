import subprocess

import pytest

import dami_gpu_idle as gpu


def test_wait_resets_on_process_or_error(monkeypatch):
    monkeypatch.setattr(gpu, "device_uuid", lambda dev: "GPU-test")
    states = iter([True, True, False, True, None, True, True, True])
    sleeps = []
    monkeypatch.setattr(gpu.time, "sleep", sleeps.append)

    def sample(uuid):
        assert uuid == "GPU-test"
        value = next(states)
        if value is None:
            raise subprocess.TimeoutExpired("nvidia-smi", 15)
        return value, "sample"

    monkeypatch.setattr(gpu, "status", sample)
    gpu.wait_idle("cuda:0")
    assert sleeps == [30]*7


@pytest.mark.parametrize("proc,util,mem,expected", [
    ("", "0 %", "2 MiB", True),
    ("<process_info><type>G</type></process_info>", "0 %", "0 MiB", False),
    ("<process_info><type>C</type></process_info>", "0 %", "0 MiB", False),
    ("", "1 %", "0 MiB", False),
    ("", "0 %", "1000 MiB", False),
    ("N/A", "0 %", "0 MiB", None),
    ("", "N/A", "0 MiB", None),
])
def test_gpu_status(monkeypatch, proc, util, mem, expected):
    xml = f"""<nvidia_smi_log><gpu><uuid>GPU-test</uuid><processes>{proc}</processes>
    <utilization><gpu_util>{util}</gpu_util></utilization>
    <fb_memory_usage><used>{mem}</used></fb_memory_usage></gpu></nvidia_smi_log>"""
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: xml)
    if expected is None:
        with pytest.raises(ValueError):
            gpu.status("GPU-test")
    else:
        assert gpu.status("GPU-test")[0] is expected
    with pytest.raises(ValueError):
        gpu.status("GPU-wrong")
