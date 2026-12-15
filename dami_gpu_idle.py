"""Wait before creating a CUDA context on a Linux training host."""
import ctypes
import subprocess
import time
import xml.etree.ElementTree as ET
from uuid import UUID


def device_uuid(device):
    # Resolve the logical ordinal under CUDA_VISIBLE_DEVICES. No context,
    # allocation or kernels. Physical nvidia-smi ordering may differ.
    prefix, sep, ordinal = device.partition(":")
    if prefix != "cuda" or not sep or not ordinal.isdecimal():
        raise ValueError("Expected cuda:N")
    driver = ctypes.CDLL("libcuda.so.1")
    handle = ctypes.c_int()
    raw = ctypes.create_string_buffer(16)
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(handle), int(ordinal))
            or driver.cuDeviceGetUuid(raw, handle)):
        raise RuntimeError("Unable to resolve CUDA device UUID")
    return "GPU-" + str(UUID(bytes=raw.raw))


def status(uuid):
    xml = subprocess.check_output(["nvidia-smi", "-i", uuid, "-q", "-x"], timeout=15)
    cards = ET.fromstring(xml).findall("gpu")
    if len(cards) != 1 or cards[0].findtext("uuid") != uuid:
        raise ValueError("GPU identity mismatch")
    gpu = cards[0]
    procs = gpu.find("processes")
    if procs is None or (procs.text or "").strip() not in ("", "No running processes found"):
        raise ValueError("GPU process information unavailable")
    if len(procs):
        return False, "active GPU processes"
    util = gpu.findtext("utilization/gpu_util", "").split()
    used = gpu.findtext("fb_memory_usage/used", "").split()
    if (util[1:] != ["%"] or used[1:] != ["MiB"] or
            not util[0].isdigit() or not used[0].isdigit()):
        raise ValueError("GPU utilization or memory unavailable")
    # A small driver footprint can remain even on a headless card.
    return int(util[0]) == 0 and int(used[0]) <= 32, f"{util[0]}%, {used[0]} MiB"


def wait_idle(device):
    uuid = device_uuid(device)
    consecutive = 0
    while True:
        try:
            idle, message = status(uuid)
        except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError) as error:
            idle, message = False, str(error)
        consecutive = consecutive + 1 if idle else 0
        print(f"{device} {uuid}: {message}, idle checks {consecutive}/3", flush=True)
        if consecutive == 3:
            return
        time.sleep(30)
