import os, platform
import psutil


def on_wine():
    if os.name != "nt":
        return False
    import ctypes

    return hasattr(ctypes.windll.ntdll, "wine_get_version")


def cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


class Sensors:
    def __init__(self):
        self.gpu = None
        self.error = ""
        try:
            import pynvml as nv

            nv.nvmlInit()
            self.nv = nv
            self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
        except Exception as e:
            self.error = str(e)
        psutil.cpu_percent()

    def sample(self):
        m = psutil.virtual_memory()
        data = {
            "CPU": psutil.cpu_percent(),
            "RAM": m.used / 2**30,
            "Total RAM": m.total / 2**30,
        }
        if self.gpu is None:
            return data
        nv = self.nv
        for key, fn in {
            "GPU name": nv.nvmlDeviceGetName,
            "GPU": lambda g: nv.nvmlDeviceGetUtilizationRates(g).gpu,
            "VRAM": lambda g: nv.nvmlDeviceGetMemoryInfo(g).used / 2**30,
            "Total VRAM": lambda g: nv.nvmlDeviceGetMemoryInfo(g).total / 2**30,
            "Power": lambda g: nv.nvmlDeviceGetPowerUsage(g) / 1000,
            "Temperature": lambda g: nv.nvmlDeviceGetTemperature(g, 0),
            "Graphics clock": lambda g: nv.nvmlDeviceGetClockInfo(g, 0),
            "Memory clock": lambda g: nv.nvmlDeviceGetClockInfo(g, 2),
            "UUID": nv.nvmlDeviceGetUUID,
        }.items():
            try:
                data[key] = fn(self.gpu)
            except nv.NVMLError:
                pass
        return data


class CounterProvider:
    """Optional hardware backend. Each sample must match the measured device, interval and math format."""

    def sample(self, device, precision):
        # Return FLOPS, peak FLOPS and bytes/s from a supported profiler, or omit unavailable keys.
        return {}
