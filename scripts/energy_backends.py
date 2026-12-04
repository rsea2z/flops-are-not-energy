"""Energy measurement backends.

- IPGEnergy: Intel Power Gadget EnergyLib (Windows, CPU package/processor energy).
- NVMLEnergy: pynvml GPU power (Linux/Windows with NVIDIA).
"""
from __future__ import annotations

import ctypes
import time


class IPGEnergy:
    """Cumulative-energy backend via Intel Power Gadget EnergyLib64.

    Protocol (per Intel docs): ReadSample() twice, then GetPowerData for a
    power-type MSR (func == 1) returns [avg_W, cumulative_J, cumulative_mWh].
    Energy over an interval = difference of cumulative_J.
    """

    def __init__(self, dll_path: str = r"C:\Program Files\Intel\Power Gadget 3.6\EnergyLib64.dll"):
        self.lib = ctypes.WinDLL(dll_path)
        rc = self.lib.IntelEnergyLibInitialize()
        if rc != 1:
            raise RuntimeError(f"IntelEnergyLibInitialize failed: {rc}")
        n = ctypes.c_int()
        self.lib.GetNumMsrs(ctypes.byref(n))
        self.power_msrs = {}
        for i in range(n.value):
            buf = ctypes.create_unicode_buffer(64)
            fn = ctypes.c_int()
            self.lib.GetMsrName(i, buf)
            self.lib.GetMsrFunc(i, ctypes.byref(fn))
            if fn.value == 1:
                self.power_msrs[buf.value] = i
        if "Processor" not in self.power_msrs:
            raise RuntimeError(f"No Processor power MSR; available: {self.power_msrs}")
        self.msr = self.power_msrs["Processor"]
        self.lib.GetPowerData.restype = ctypes.c_bool
        # warm up / discard first sample
        self.lib.ReadSample()
        time.sleep(0.05)
        self.lib.ReadSample()

    def read_energy_j(self) -> float:
        self.lib.ReadSample()
        data = (ctypes.c_double * 3)()
        ln = ctypes.c_int(3)
        self.lib.GetPowerData(0, self.msr, data, ctypes.byref(ln))
        return float(data[1])


class NVMLEnergy:
    """GPU power backend via pynvml (nvidia-ml-py)."""

    def __init__(self, device: int = 0):
        import pynvml

        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device)

    def power_w(self) -> float:
        return self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
