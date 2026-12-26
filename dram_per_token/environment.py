"""Describe the machine state that a measurement depends on. No personal identifiers."""

import ctypes
import platform
import subprocess
from datetime import datetime


def _output(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def swap_used() -> str:
    return _output("sysctl", "-n", "vm.swapusage").split("used = ")[1].split()[0]


def display() -> str:
    """Drawing the screen reads DRAM, and takes several percent of what a read loop can reach."""
    graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    return "asleep" if graphics.CGDisplayIsAsleep(graphics.CGMainDisplayID()) else "on"


def describe() -> dict[str, str]:
    power = _output("pmset", "-g", "batt").splitlines()[0]
    low_power = [w for w in _output("pmset", "-g").splitlines() if "lowpowermode" in w]
    return {
        "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "chip": _output("sysctl", "-n", "machdep.cpu.brand_string"),
        "model": _output("sysctl", "-n", "hw.model"),
        "macos": platform.mac_ver()[0],
        "power": "battery" if "Battery" in power else "ac",
        "low_power_mode": low_power[0].split()[-1] if low_power else "unknown",
        "swap_used": swap_used(),
        "display": display(),
    }
