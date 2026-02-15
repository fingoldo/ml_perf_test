# sudo apt-get install dmidecode lshw
# pip install numpy catboost xgboost lightgbm
# pip install platform xmltodict pypiwin32 tqdm
# pip install gpu-info gputil py-cpuinfo psutil numba scikit-learn

from typing import *

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal imports
# ----------------------------------------------------------------------------------------------------------------------------

# CPU info
import cpuinfo, psutil

# GPU info
import GPUtil

import numpy as np

# ML libs: boostings
import catboost as cb

# ML libs: neural networks

import os
import sys
import time
import tqdm
import timeit
import platform
import importlib
import xmltodict
import subprocess

from collections import Counter

from tabular_ml_perf_server import init_client_session

# ----------------------------------------------------------------------------------------------------------------------------
# Inits
# ----------------------------------------------------------------------------------------------------------------------------

RANDOM_SEED = 42
LIBS_OF_INTEREST = "numpy numba catboost lightgbm xgboost dask wmi torch lightning sklearn"

# ----------------------------------------------------------------------------------------------------------------------------
# String & float utilities
# ----------------------------------------------------------------------------------------------------------------------------


def find_between(s: str, start: str, end: str, idx1: Optional[int] = 0, idx2: Optional[int] = None) -> Optional[str]:
    """Finds a substring located in a text between the start and end strings, optionally from indices idx1 till idx2."""

    if not s:
        return

    if not idx2:
        idx2 = len(s)
    if len(start) == 0:
        p1 = 0
    else:
        p1 = s.find(start, idx1, idx2)
    if p1 >= 0:
        p1 = p1 + len(start)
        if len(end) == 0:
            p2 = len(s)
        else:
            p2 = s.find(end, p1, idx2)
        if p2 >= 0:
            return s[p1:p2]


def is_float(string):
    try:
        float(str(string).replace(",", ""))
        return True
    except ValueError:
        return False


def to_float(string):
    return float(str(string).replace(",", ""))


def remove_json_attributes(json_obj: dict, attributes: Sequence) -> None:
    if json_obj is None:
        return
    for attr in attributes:
        if attr in json_obj:
            del json_obj[attr]


def remove_json_defaults(
    json_obj: dict, attr_values: Optional[List[dict]] = None, warn_if_not_default: Optional[bool] = False, obj_id: Optional[str] = ""
) -> None:
    if json_obj is None or attr_values is None:
        return
    for attr, default_value in attr_values.items():
        if attr in json_obj:
            if json_obj.get(attr) == default_value:
                del json_obj[attr]
            else:
                if warn_if_not_default:
                    logger.warning("%s field not equals %s in object %s %s" % (attr, default_value, str(json_obj)[:20], obj_id))


def sort_dict_by_key(dct: dict, reverse: bool = False) -> dict:
    return dict(sorted(dct.items(), reverse=reverse))


def run_from_ipython():
    try:
        __IPYTHON__
        return True
    except NameError:
        return False


def tqdmu(*args, **kwargs):

    if run_from_ipython():
        try:
            res = tqdm.tqdm_notebook(*args, **kwargs)
        except Exception as e:
            res = tqdm.tqdm(*args, **kwargs)
        return res
    else:
        return tqdm.tqdm(*args, **kwargs)


# ----------------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------------


def decode_memory_type(memory_type) -> str:
    memory_types = {
        0: "Unknown",
        1: "Other",
        2: "DRAM",
        3: "Synchronous DRAM",
        4: "Cache DRAM",
        5: "EDO",
        6: "EDRAM",
        7: "VRAM",
        8: "SRAM",
        9: "RAM",
        10: "ROM",
        11: "Flash",
        12: "EEPROM",
        13: "FEPROM",
        14: "EPROM",
        15: "CDRAM",
        16: "3DRAM",
        17: "SDRAM",
        18: "SGRAM",
        19: "RDRAM",
        20: "DDR",
        21: "DDR2",
        22: "DDR2 FB-DIMM",
        24: "DDR3",
        25: "FBD2",
        26: "DDR4",
    }
    return memory_types.get(memory_type, "Unknown")


def decode_cpu_upgrade_method(upgrade_method: int) -> str:
    upgrade_method_dict = {
        1: "Other",
        2: "Unknown",
        3: "Daughter Board",
        4: "ZIF Socket",
        5: "Replaceable Piggy Back",
        6: "None",
        7: "LIF Socket",
        8: "Slot 1",
        9: "Slot 2",
        10: "370 Pin Socket",
        11: "Slot A",
        12: "Slot M",
        13: "Socket 423",
        14: "Socket A (Socket 462)",
        15: "Socket 478",
        16: "Socket 754",
        17: "Socket 940",
        18: "Socket 939",
        19: "Socket mPGA604",
        20: "Socket LGA771",
        21: "Socket LGA775",
        22: "Socket S1",
        23: "Socket AM2",
        24: "Socket F (1207)",
        25: "Socket LGA1366",
        26: "Socket G34",
        27: "Socket AM3",
        28: "Socket C32",
        29: "Socket LGA1156",
        30: "Socket LGA1567",
        31: "Socket PGA988A",
        32: "Socket BGA1288",
        33: "Socket rPGA988B",
        34: "Socket BGA1023",
        35: "Socket BGA1224",
        36: "Socket LGA1155",
        37: "Socket LGA1356",
        38: "Socket LGA2011",
        39: "Socket FS1",
        40: "Socket FS2",
        41: "Socket FM1",
        42: "Socket FM2",
        43: "Socket LGA2011-3",
        44: "Socket LGA1356-3",
        45: "Socket LGA1150",
        46: "Socket BGA1168",
        47: "Socket BGA1234",
        48: "Socket BGA1364",
        49: "Socket AM4",
        50: "Socket LGA1151",
        51: "Socket BGA1356",
        52: "Socket LGA3647-1",
        53: "Socket SP3",
        54: "Socket SP3r2",
        55: "Socket LGA2066",
        56: "Socket BGA1392",
        57: "Socket BGA1515",
        58: "Socket BGA1528",
        59: "Socket LGA4189",
    }

    return upgrade_method_dict.get(upgrade_method, "Unknown")


availability_dict = {
    3: "Running or Full Power",
    4: "Warning",
    5: "In Test",
    6: "Not Applicable",
    7: "Power Off",
    8: "Off Line",
    9: "Off Duty",
    10: "Degraded",
    11: "Not Installed",
    12: "Install Error",
    13: "Power Save - Unknown",
    14: "Power Save - Low Power Mode",
    15: "Power Save - Standby",
    16: "Power Cycle",
    17: "Power Save - Warning",
    18: "Paused",
    19: "Not Ready",
    20: "Not Configured",
    21: "Quiesced",
}

characteristics_dict = {
    0: "Reserved",
    1: "Unknown",
    2: "32-bit Processor",
    3: "64-bit Processor",
    4: "Supports Hyper-Threading",
    5: "Supports Power Management",
    6: "Supports Enhanced Virus Protection",
    7: "Supports Multi-Core",
    8: "Supports Hardware-Thread",
    9: "Supports Execute Protection",
    10: "Supports Enhanced Virtualization",
    11: "Supports Speed Step",
}

# ----------------------------------------------------------------------------------------------------------------------------
# Large memory pages support
# ----------------------------------------------------------------------------------------------------------------------------


def check_huge_pages_linux():
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if "HugePages_Total" in line:
                    huge_pages_total = int(line.split()[1])
                    return huge_pages_total > 0
    except Exception as e:
        print(f"Error checking huge pages: {e}")
    return False


def check_large_pages_windows():

    import ctypes
    from ctypes import wintypes

    try:
        # Get the minimum size for large pages
        GetLargePageMinimum = ctypes.windll.kernel32.GetLargePageMinimum
        GetLargePageMinimum.restype = ctypes.c_size_t
        large_page_size = GetLargePageMinimum()
        return large_page_size > 0
    except Exception as e:
        print(f"Error checking large pages: {e}")
    return False


def check_huge_pages_macos():
    try:
        output = subprocess.check_output(["vm_stat"]).decode()
        for line in output.split("\n"):
            if "Pages free" in line or "Pages active" in line:
                # If vm_stat is working and outputting memory pages, THP is managed by the OS.
                return True
    except Exception as e:
        print(f"Error checking transparent huge pages: {e}")
    return False


def check_large_pages_support():
    system = platform.system()
    if system == "Linux":
        return check_huge_pages_linux()
    elif system == "Windows":
        return check_large_pages_windows()
    elif system == "Darwin":
        return check_huge_pages_macos()
    else:
        logger.warning(f"Unsupported operating system: {system}")


# ----------------------------------------------------------------------------------------------------------------------------
# Power & battery
# ----------------------------------------------------------------------------------------------------------------------------


def get_linux_power_plan():
    governors = []
    for cpu in os.listdir("/sys/devices/system/cpu/"):
        if cpu.startswith("cpu") and cpu[3:].isdigit():
            with open(f"/sys/devices/system/cpu/{cpu}/cpufreq/scaling_governor", "r") as f:
                governors.append(f.read().strip())
    return sorted(list(Counter(governors).keys()))


def get_macos_power_plan():
    res = subprocess.run(["pmset", "-g", "custom"], capture_output=True, text=True).stdout
    if not res:
        return
    return dict(plan_full_name=res)


def get_windows_power_plan_cmd():
    """
    example outputs:
        Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)
        Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (HP Recommended)
    """
    res = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout
    if not res:
        return

    guid = find_between(res, "Power Scheme GUID: ", "  ")
    plan_name = find_between(res, "(", ")")

    if guid and plan_name:
        return dict(plan_guid=guid, plan_name=plan_name)
    else:
        return dict(plan_full_name=res)


def get_windows_power_plan():
    import wmi

    c = wmi.WMI(namespace="root\cimv2\power")
    for plan in c.Win32_PowerPlan():
        if plan.IsActive:
            return dict(plan_guid=plan.InstanceID, plan_name=plan.ElementName)


def get_power_plan() -> dict:
    current_system = platform.system()
    if current_system == "Windows":
        power_plan = get_windows_power_plan()
    elif current_system == "Darwin":
        power_plan = get_macos_power_plan()
    else:
        power_plan = get_linux_power_plan()
    return power_plan


def get_battery_info() -> dict:

    battery_info = psutil.sensors_battery()
    if battery_info:
        battery_info = battery_info._asdict()

    return battery_info


# ----------------------------------------------------------------------------------------------------------------------------
# Windows-specific info (WMI etc)
# ----------------------------------------------------------------------------------------------------------------------------


def dict_to_tuple(d: dict):
    # Function to convert dictionary to tuple for hashing
    return tuple(sorted(d.items()))


def get_wmi_obj_as_dict(
    obj: object,
    exclude_pros: Sequence = set(),
    ensure_float: Sequence = set(),
    ensure_int: Sequence = set(),
    skip_values: Sequence = set([None, "To Be Filled By O.E.M."]),
    strip_strings: bool = True,
) -> dict:
    res = {}
    for prop in obj.properties.keys():
        if prop not in exclude_pros:
            try:
                prop_value = getattr(obj, prop)
                if prop_value not in skip_values:
                    if prop in ensure_float or prop in ensure_int:
                        try:
                            prop_value = to_float(prop_value)
                            if prop in ensure_int:
                                prop_value = int(prop_value)
                        except Exception as e:
                            logger.warning(f"Could not convert {prop} {prop_value} to number.")

                    if isinstance(prop_value, str):
                        if strip_strings:
                            prop_value = prop_value.strip()
                    if prop_value not in ("",):
                        res[prop] = prop_value
            except:
                pass
    return res


def summarize_devices(
    devices: Sequence,
    exclude_pros: Sequence = set(),
    ensure_float: Sequence = set(),
    ensure_int: Sequence = set(),
    exclude_contains: dict = {},
):
    summary = []
    for device in devices:
        parsed_device = get_wmi_obj_as_dict(device, exclude_pros=exclude_pros, ensure_float=ensure_float, ensure_int=ensure_int)
        skip_device = False
        for key, value in exclude_contains.items():
            if key in parsed_device:
                if value in str(parsed_device[key]):
                    skip_device = True
        if not skip_device:
            summary.append(dict_to_tuple(parsed_device))

    return [{"item": dict(k), "Count": v} for k, v in Counter(summary).items()]


def get_wmi_cpuinfo() -> dict:

    import wmi

    c = wmi.WMI()

    return summarize_devices(
        c.Win32_Processor(),
        exclude_pros="CreationClassName SystemCreationClassName DeviceID SystemName ProcessorId SerialNumber Status StatusInfo LoadPercentage AssetTag Description".split(),
    )


def summarize_system_info():
    """All hardware & software info except CPU."""

    import wmi

    c = wmi.WMI()

    res = {}
    res["GPU"] = summarize_devices(
        c.Win32_VideoController(),
        exclude_contains={"AdapterCompatibility": "Virtual"},
        ensure_int="CurrentNumberOfColors".split(),
        exclude_pros="CreationClassName SystemCreationClassName DeviceID PNPDeviceID InfFilename InfSection Name SystemName InstalledDisplayDrivers DeviceID Status Caption Description".split(),
    )

    res["RAM"] = summarize_devices(
        c.Win32_PhysicalMemory(),
        ensure_int="Capacity".split(),
        exclude_pros="BankLabel DeviceLocator InstallDate SerialNumber SKU Tag CreationClassName Caption Description Name PositionInRow".split(),
    )

    res["PhysicalMemoryArray"] = summarize_devices(
        c.Win32_PhysicalMemoryArray(),
        ensure_int="MaxCapacityEx".split(),
        exclude_pros="BankLabel DeviceLocator InstallDate SerialNumber SKU Tag CreationClassName Caption Description Name PositionInRow".split(),
    )

    res["CACHE"] = summarize_devices(
        c.Win32_CacheMemory(),
        ensure_int="NumberOfBlocks BlockSize".split(),
        exclude_pros="CreationClassName SystemCreationClassName DeviceID SystemName Caption Description Name Status StatusInfo CurrentSRAM SupportedSRAM".split(),
    )
    res["BOARD"] = summarize_devices(
        c.Win32_BaseBoard(),
        ensure_int="NumberOfBlocks BlockSize".split(),
        exclude_pros="CreationClassName SystemCreationClassName DeviceID SerialNumber Status StatusInfo Caption Description Name Tag ConfigOptions".split(),
    )
    res["BIOS"] = summarize_devices(
        c.Win32_BIOS(), exclude_pros="CreationClassName SystemCreationClassName DeviceID PNPDeviceID Status SystemName Caption Description Name Tag ".split()
    )

    res["OS"] = summarize_devices(
        c.Win32_OperatingSystem(),
        exclude_pros="CreationClassName CSCreationClassName SystemCreationClassName DeviceID PNPDeviceID Status BootDevice CSName FreePhysicalMemory FreeSpaceInPagingFiles FreeVirtualMemory InstallDate NumberOfLicensedUsers NumberOfProcesses NumberOfUsers Name Organization RegisteredUser SerialNumber SizeStoredInPagingFiles SystemDevice SystemDirectory SystemDrive TotalVirtualMemorySize TotalVisibleMemorySize WindowsDirectory LastBootUpTime LocalDateTime".split(),
    )

    return res


# ----------------------------------------------------------------------------------------------------------------------------
# Linux-specific info (CPU, Board etc)
# ----------------------------------------------------------------------------------------------------------------------------


def get_linux_board_info():
    board_info = {}
    try:
        with open("/sys/devices/virtual/dmi/id/board_vendor", "r") as f:
            board_info["Vendor"] = f.read().strip()
        with open("/sys/devices/virtual/dmi/id/board_name", "r") as f:
            board_info["Name"] = f.read().strip()
        with open("/sys/devices/virtual/dmi/id/board_version", "r") as f:
            board_info["Version"] = f.read().strip()
    except FileNotFoundError as e:
        logger.error(f"Error reading board information: {e}")
    return board_info


def get_lscpu_info():
    """
    Gets the lscpu information as a dictionary.

    Returns:
        dict: A dictionary containing the lscpu information.
    Example:
    {'Architecture': 'x86_64', 'CPU op-mode(s)': '32-bit, 64-bit', 'Byte Order': 'Little Endian', 'Address sizes':
        '46 bits physical, 48 bits virtual', 'CPU(s)': 6, 'On-line CPU(s) list': '0-5', 'Thread(s) per core': 1,
        'Core(s) per socket': 1, 'Socket(s)': 6, 'NUMA node(s)': 1, 'Vendor ID': 'GenuineIntel', 'CPU family': 6,
        'Model': 79, 'Model name': 'Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz', 'Stepping': 1, 'CPU MHz': 2199.998,
        'BogoMIPS': 4399.99, 'Hypervisor vendor': 'KVM', 'Virtualization type': 'full', 'L1d cache': '96 KiB',
        'L1i cache': '96 KiB', 'L2 cache': '768 KiB', 'L3 cache': '55 MiB', 'NUMA node0 CPU(s)': '0-5',
        'Flags': 'fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr
        sse sse2 ss syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon rep_good nopl xtopology cpuid
        tsc_known_freq pni pclmulqdq ssse3 fma cx16 pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer
        aes xsave avx f16c rdrand hypervisor lahf_lm abm 3dnowprefetch invpcid_single pti ssbd ibrs ibpb stibp
        fsgsbase tsc_adjust bmi1 hle avx2 smep bmi2 erms invpcid rtm rdseed adx smap xsaveopt arat md_clear'}


    """
    lscpu_dict = {}
    try:
        output = subprocess.check_output(["lscpu"], text=True)

        for line in output.split("\n"):
            if ":" in line:
                key, value = line.split(":", 1)
                if "Vulnerability" not in key:
                    value = value.strip()
                    if isinstance(value, str) and is_float(value):
                        value = to_float(value)
                        if value.is_integer():
                            value = int(value)
                    lscpu_dict[key.strip()] = value

        if "Flags" in lscpu_dict:
            lscpu_dict["Flags"] = " ".join(sorted(lscpu_dict["Flags"].split(" ")))
    except Exception as e:
        print(f"An error occurred while running lscpu: {e}")
        return

    return sort_dict_by_key(lscpu_dict)


def parse_dmidecode_info(
    skip_keys: Sequence = set(
        [
            "Address",
            "Asset Tag",
            "Locator",
            "Bank Locator",
            "ID",
            "UUID",
            "OEM Information",
            "Serial Number",
            "Socket Designation",
        ],
    ),
    skip_values: Sequence = set(["Not Provided", "Unknown", "Not Specified", "Unspecified", "None", "To Be Filled By O.E.M.", "", None]),
) -> dict:
    """Run the dmidecode command and capture its output."""
    try:
        result = subprocess.run(["sudo", "dmidecode"], capture_output=True, text=True)
    except Exception as e:
        logger.error(f"dmidecode running problem: {e}")
        return
    output = result.stdout

    """Parse the output of dmidecode command."""

    interesting_sections = "BIOS;System;Chassis;Processor;Memory Device;Base Board;Memory Controller;Memory Module;Cache;System Configuration Options;Portable Battery;Voltage Probe".split(
        ";"
    )
    sections_to_avoid = "Memory Array Mapped Address;System Boot Information".split(";")

    summary = []
    section_dict = {}
    features_name = None
    for line in output.splitlines():
        if line.startswith("\t"):
            if keep_section:
                if ":" in line:
                    key, value = map(str.strip, line.split(":", 1))
                    if value == "":
                        features_name = key
                        features = []
                    else:
                        if features_name and features:
                            section_dict[features_name] = tuple(sorted(features))
                            features = []
                        features_name = None
                    if key not in skip_keys and value not in skip_values and not (key.endswith("Handle")):
                        if isinstance(value, str):
                            value = value.strip()
                            if "Version" not in key and "Revision" not in key and is_float(value):
                                value = to_float(value)
                        if isinstance(value, float) and value.is_integer():
                            value = int(value)
                        section_dict[key] = value
                else:
                    if features_name and line.startswith("\t\t"):
                        features.append(line.strip())
        elif line.strip():

            if section_dict:
                if features_name and features:
                    section_dict[features_name] = tuple(sorted(features))
                    features = []
                features_name = None
                section_dict["ItemType"] = current_section
                summary.append(dict_to_tuple(section_dict))
                section_dict = {}

            current_section = line.strip()

            keep_section = False
            for interesting_section in interesting_sections:
                if interesting_section in current_section:
                    keep_section = True
                    break
            if keep_section:
                if current_section in sections_to_avoid:
                    keep_section = False
    if section_dict:
        if features_name and features:
            section_dict[features_name] = tuple(sorted(features))
            features = []
        features_name = None
        section_dict["ItemType"] = current_section
        summary.append(dict_to_tuple(section_dict))

    return [{"item": dict(k), "Count": v} for k, v in Counter(summary).items()]


# ----------------------------------------------------------------------------------------------------------------------------
# Resources monitoring
# ----------------------------------------------------------------------------------------------------------------------------


def get_own_memory_usage() -> float:
    """Return RAM usage of our own Python process"""
    try:
        pid = os.getpid()
        py = psutil.Process(pid)
        memory_usage = py.memory_info()[0] / 2.0**30  # memory usage in GB
    except Exception as e:
        logger.exception(e)
    else:
        return memory_usage


def ensure_idle_devices(
    duration_seconds: int = 5,
    max_cpu_load_percent: float = 10.0,
    min_cpu_free_ram_gb: float = 1.0,
    max_gpu_load_percent: float = 15.0,
    min_gpu_free_ram_gb: float = 1.0,
    gpu_ids: list = [],
):
    """
    Ensures that all CPU cores and selected GPU devices have at least the desired amount of free RAM
    and at most specified utilization % for a specified period of time in seconds. Does it by measuring
    load and free RAM each second. If conditions are not met, starts counting anew.
    As long as for the desired number of seconds conditions are met, exits.
    Uses psutil.cpu_percent(percpu=False) and psutil.virtual_memory() to monitor CPU load and CPU RAM usage.
    Uses GPUtil calls to monitor GPU load and GPU RAM usage.
    """
    if not (0 <= max_cpu_load_percent <= 100):
        raise ValueError("max_cpu_load_percent must be between 0 and 100")
    if not (0 <= max_gpu_load_percent <= 100):
        raise ValueError("max_gpu_load_percent must be between 0 and 100")

    print(f"Ensuring idle devices for {duration_seconds} seconds with the following conditions:")
    print(
        f"  Max CPU load: {max_cpu_load_percent}%, Min CPU free RAM: {min_cpu_free_ram_gb} GB, Max GPU load: {max_gpu_load_percent}%, Min GPU free RAM: {min_gpu_free_ram_gb} GB. GPU IDs to check: {gpu_ids if gpu_ids else 'All'}."
    )

    def check_cpu_initial_conditions():
        total_cpu_ram_gb = psutil.virtual_memory().total / (1024**3)  # Convert to GB
        if min_cpu_free_ram_gb > total_cpu_ram_gb:
            print(f"Requested CPU free RAM ({min_cpu_free_ram_gb} GB) exceeds total available RAM ({total_cpu_ram_gb:.2f} GB)")
            return False
        return True

    def check_gpu_initial_conditions():
        gpus = GPUtil.getGPUs()
        for gpu in gpus:
            if gpu_ids and gpu.id not in gpu_ids:
                continue
            total_gpu_ram_gb = gpu.memoryTotal / 1024  # Convert to GB
            if min_gpu_free_ram_gb > total_gpu_ram_gb:
                print(f"Requested GPU {gpu.id} free RAM ({min_gpu_free_ram_gb} GB) exceeds total available RAM ({total_gpu_ram_gb:.2f} GB)")
                return False
        return True

    if not check_cpu_initial_conditions() or not check_gpu_initial_conditions():
        return False

    def check_cpu_conditions():
        cpu_load_percent = psutil.cpu_percent(percpu=False)
        cpu_free_ram_gb = psutil.virtual_memory().available / (1024**3)  # Convert to GB
        mes = ""
        if cpu_load_percent > max_cpu_load_percent:
            if mes:
                mes += " "
            mes += f"CPU load too high: {cpu_load_percent:.2f}% > {max_cpu_load_percent:.2f}%"
            print()
        if cpu_free_ram_gb < min_cpu_free_ram_gb:
            if mes:
                mes += " "
            mes += f"CPU free RAM too low: {cpu_free_ram_gb:.2f} GB < {min_cpu_free_ram_gb:.2f} GB"
        if mes:
            print(mes)
        return cpu_load_percent <= max_cpu_load_percent and cpu_free_ram_gb >= min_cpu_free_ram_gb

    def check_gpu_conditions():
        gpus = GPUtil.getGPUs()
        all_conditions_met = True
        for gpu in gpus:
            if gpu_ids and gpu.id not in gpu_ids:
                continue
            gpu_load_percent = gpu.load * 100  # Convert to percentage
            gpu_free_ram_gb = gpu.memoryFree / 1024  # Convert to GB
            mes = ""
            if gpu_load_percent > max_gpu_load_percent:
                if mes:
                    mes += " "
                mes += f"GPU {gpu.id} load too high: {gpu_load_percent:.2f}% > {max_gpu_load_percent:.2f}%"
                all_conditions_met = False
            if gpu_free_ram_gb < min_gpu_free_ram_gb:
                if mes:
                    mes += " "
                mes += f"GPU {gpu.id} free RAM too low: {gpu_free_ram_gb:.2f} GB < {min_gpu_free_ram_gb:.2f} GB"
                all_conditions_met = False
            if mes:
                print(mes)
        return all_conditions_met

    start_time = time.time()

    while True:
        if check_cpu_conditions() and check_gpu_conditions():
            elapsed_time = time.time() - start_time
            if elapsed_time >= duration_seconds:
                return True
        else:
            start_time = time.time()

        time.sleep(1)


# ----------------------------------------------------------------------------------------------------------------------------
# OS & Soft
# ----------------------------------------------------------------------------------------------------------------------------


def get_os_info() -> dict:

    info = {}

    current_system = platform.system()
    info["system"] = current_system
    info["machine"] = platform.machine()
    info["version"] = platform.version()
    info["platform"] = platform.platform()

    architecture = platform.architecture()
    if isinstance(architecture, tuple):
        architecture = ", ".join(architecture)

    info["architecture"] = architecture
    if current_system == "Windows":
        info["edition"] = platform.win32_edition()

    return info


def get_python_info() -> dict:
    res = {}
    res["implementation"] = platform.python_implementation()
    res["version"] = platform.python_version()
    res["sys_version"] = sys.version

    return res


def get_libs_versions(libs: Union[Sequence, str] = "numpy pandas numba", sep: str = " ") -> dict:

    if isinstance(libs, str):
        libs = libs.split(sep)

    res = {}

    for modulename in libs:
        try:
            tmp = importlib.import_module(modulename)
            version = tmp.__version__
            res[modulename] = version
        except Exception as e:
            pass
    return res


# ----------------------------------------------------------------------------------------------------------------------------
# CPU
# ----------------------------------------------------------------------------------------------------------------------------


def get_cpu_info():
    cpu_info = cpuinfo.get_cpu_info()
    for key in "python_version cpuinfo_version hz_advertised hz_advertised_friendly hz_actual hz_actual_friendly count".split():
        if key in cpu_info:
            del cpu_info[key]
    if "flags" in cpu_info:
        flags = cpu_info.get("flags", [])
        if isinstance(flags, (list, tuple)):
            cpu_info["flags"] = " ".join(sorted(flags))
    return sort_dict_by_key(cpu_info)


# ----------------------------------------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------------------------------------

CUDA_SM_TO_CORES = {
    30: 192,
    32: 192,
    35: 192,
    37: 192,
    50: 128,
    52: 128,
    53: 128,
    60: 64,
    61: 128,
    62: 128,
    70: 64,
    72: 64,
    75: 64,
    80: 64,
    86: 128,
    87: 128,
    89: 128,
    90: 128,
}


def get_gpu_cuda_capabilities(device_id: int = 0, cu_device_token: str = "CU_DEVICE_ATTRIBUTE_") -> dict:
    from numba.cuda.cudadrv import enums
    from numba import cuda

    res = {}
    cuda.select_device(device_id)
    device = cuda.get_current_device()
    attribs = [name.replace(cu_device_token, "") for name in dir(enums) if name.startswith(cu_device_token)]

    for attr in attribs:
        res[attr] = getattr(device, attr)

    remove_json_attributes(res, ["PCI_BUS_ID"])
    remove_json_defaults(
        res,
        {
            "PCI_DEVICE_ID": 0,
            "PCI_DOMAIN_ID": 0,
        },
    )
    if "COMPUTE_CAPABILITY_MAJOR" in res and "COMPUTE_CAPABILITY_MINOR" in res and "MULTIPROCESSOR_COUNT" in res:
        cuda_float_version = int(res["COMPUTE_CAPABILITY_MAJOR"]) * 10 + int(res["COMPUTE_CAPABILITY_MINOR"])
        cores_per_sm = CUDA_SM_TO_CORES.get(cuda_float_version, 128)
        res["TOTAL_CUDA_CORES"] = cores_per_sm * int(res["MULTIPROCESSOR_COUNT"])

    return sort_dict_by_key(res)


def get_nvidia_smi_info(
    include_ids: bool = False,
    include_stats: bool = True,
):
    # Run the nvidia-smi command with the -x flag to get XML output
    result = subprocess.run(
        [
            "nvidia-smi",
            "-q",
            "-x",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Check if the command executed successfully
    if result.returncode != 0:
        logger.error(f"Error running nvidia-smi: {result.stdout} {result.stderr}")
        return

    result = result.stdout

    res = xmltodict.parse(result, force_list=["gpu"])
    res = res.get("nvidia_smi_log")

    remove_json_attributes(res, ["timestamp", "processes"])
    for gpu in res.get("gpu", []):
        remove_json_defaults(
            gpu,
            {
                "addressing_mode": "None",
                "mig_devices": "None",
                "accounting_mode": "Disabled",
                "minor_number": "0",
                "multigpu_board": "No",
                "display_mode": "Enabled",
                "display_active": "Enabled",
                "persistence_mode": "Enabled",
                "gpu_virtualization_mode": {"virtualization_mode": "None", "host_vgpu_mode": "N/A", "vgpu_heterogeneous_mode": "N/A"},
                "gpu_reset_status": {"reset_required": "No", "drain_and_reset_recommended": "N/A"},
                "cc_protected_memory_usage": {"total": "0 MiB", "used": "0 MiB", "free": "0 MiB"},
                "encoder_stats": {"session_count": "0", "average_fps": "0", "average_latency": "0"},
                "fbc_stats": {"session_count": "0", "average_fps": "0", "average_latency": "0"},
            },
        )
        remove_json_defaults(gpu, {"gpu_virtualization_mode": {"virtualization_mode": "None", "host_vgpu_mode": "N/A"}})

        remove_json_attributes(
            gpu,
            "processes accounted_processes pci clocks_event_reasons clocks_throttle_reasons ecc_errors retired_pages remapped_rows module_power_readings gpu_memory_power_readings supported_clocks".split(),
        )

        if not include_ids:
            remove_json_attributes(gpu, "serial uuid board_id @id".split())

        if not include_stats:
            remove_json_attributes(
                gpu,
                "bar1_memory_usage fan_speed utilization clocks applications_clocks default_applications_clocks".split(),
            )
            fb_memory_usage = gpu.get("fb_memory_usage", {})
            if fb_memory_usage:
                remove_json_attributes(fb_memory_usage, "reserved used free".split())
            temperature = gpu.get("temperature", {})
            if temperature:
                remove_json_attributes(temperature, "gpu_temp memory_temp".split())
            power_readings = gpu.get("power_readings", {})
            if power_readings:
                remove_json_attributes(power_readings, "power_state power_draw".split())
            gpu_power_readings = gpu.get("gpu_power_readings", {})
            if gpu_power_readings:
                remove_json_attributes(gpu_power_readings, "power_state power_draw".split())

        remove_nas(gpu)

    if "gpu" in res:

        res["gpu"] = [sort_dict_by_key(gpu) for gpu in res["gpu"]]

    remove_nas(res)

    return res


def remove_nas(obj: dict):
    for key, value in obj.copy().items():
        if value == "N/A":
            del obj[key]
        else:
            if isinstance(value, dict):
                remove_nas(value)
                if not value:
                    del obj[key]
                else:
                    obj[key] = sort_dict_by_key(obj[key])
            else:
                if isinstance(value, str) and ("version" not in key) and is_float(value):
                    value = to_float(value)
                    if value.is_integer():
                        value = int(value)
                    obj[key] = value


def get_cuda_gpu_details(cuda_gpu_info: dict) -> dict:
    cuda_details = {}
    for gpu in cuda_gpu_info.get("gpu", []):
        device_id = gpu.get("gpu_module_id")
        if device_id is not None:
            gpu_product_name = gpu.get("product_name")
            if device_id not in cuda_details:
                cuda_details[device_id] = get_gpu_cuda_capabilities(device_id)
    return cuda_details


# ----------------------------------------------------------------------------------------------------------------------------
# Actual testing
# ----------------------------------------------------------------------------------------------------------------------------


def get_full_system_info():
    logger.info(f"Collecting hardware & software info of your workstation...")

    cpuid_cpu_info = get_cpu_info()

    current_system = platform.system()
    if current_system == "Windows":
        wmi_cpu_info = get_wmi_cpuinfo()
        lscpu_cpu_info = None
        dmidecode_info = None
    else:
        wmi_cpu_info = None
        lscpu_cpu_info = get_lscpu_info()
        dmidecode_info = (dmidecode_info,) = parse_dmidecode_info()

    cpufreq = psutil.cpu_freq()
    cpu_min_freq = cpufreq.min
    cpu_cur_freq = cpufreq.current
    cpu_max_freq = cpufreq.max
    cpu_num_cores = psutil.cpu_count(logical=False)
    cpu_num_threads = psutil.cpu_count(logical=True)

    ram = psutil.virtual_memory()
    ram_total_gb = ram.total / 1024**3
    large_pages_support = check_large_pages_support()

    cuda_gpu_info = get_nvidia_smi_info(include_stats=False)
    cuda_gpu_details = get_cuda_gpu_details(cuda_gpu_info=cuda_gpu_info)

    power_plan_info = get_power_plan()
    battery_info = get_battery_info()

    wmi_system_info = summarize_system_info()
    dmidecode_system_info = dmidecode_info

    os_info = get_os_info()
    python_info = get_python_info()
    libs_info = get_libs_versions(LIBS_OF_INTEREST)

    return (
        cpuid_cpu_info,
        wmi_cpu_info,
        lscpu_cpu_info,
        cpu_min_freq,
        cpu_cur_freq,
        cpu_max_freq,
        cpu_num_cores,
        cpu_num_threads,
        ram_total_gb,
        large_pages_support,
        cuda_gpu_info,
        cuda_gpu_details,
        power_plan_info,
        battery_info,
        wmi_system_info,
        dmidecode_system_info,
        os_info,
        python_info,
        libs_info,
    )


def get_benchmarking_session_id(
    cpuid_cpu_info,
    wmi_cpu_info,
    lscpu_cpu_info,
    cpu_min_freq,
    cpu_cur_freq,
    cpu_max_freq,
    cpu_num_cores,
    cpu_num_threads,
    ram_total_gb,
    large_pages_support,
    cuda_gpu_info,
    cuda_gpu_details,
    power_plan_info,
    battery_info,
    wmi_system_info,
    dmidecode_system_info,
    os_info,
    python_info,
    libs_info,
):

    logger.info(f"Receiving session token...")

    session_id = init_client_session(
        cpuid_cpu_info=cpuid_cpu_info,
        wmi_cpu_info=wmi_cpu_info,
        lscpu_cpu_info=lscpu_cpu_info,
        cpu_min_freq=cpu_min_freq,
        cpu_cur_freq=cpu_cur_freq,
        cpu_max_freq=cpu_max_freq,
        cpu_num_cores=cpu_num_cores,
        cpu_num_threads=cpu_num_threads,
        ram_total_gb=ram_total_gb,
        large_pages_support=large_pages_support,
        cuda_gpu_info=cuda_gpu_info,
        cuda_gpu_details=cuda_gpu_details,
        power_plan_info=power_plan_info,
        battery_info=battery_info,
        wmi_system_info=wmi_system_info,
        dmidecode_system_info=dmidecode_system_info,
        os_info=os_info,
        python_info=python_info,
        libs_info=libs_info,
        user_email="",
        user_ip="",
    )

    return session_id


def prepare_dataset(dataset_name: str, dataset_size: str, random_seed: int = 0, dtype: object = np.float32) -> tuple:
    assert dataset_size in ("tiny", "small", "medium", "big")

    np.random.seed(random_seed)

    if dataset_size == "tiny":
        n = 10**4
    elif dataset_size == "small":
        n = 10**5
    elif dataset_size == "medium":
        n = 10**6
    elif dataset_size == "big":
        n = 10**7
    else:
        raise ValueError(f"Unknown dataset_size {dataset_size}")

    if dataset_name == "synth_regression":
        X = np.random.random(size=(n, 1000)).astype(dtype)
        y = np.random.random(size=n).astype(dtype)

        if dataset_size == "small":
            pass
            # assert np.allclose(X.sum(), 4999930.0)

    return X, y


def get_available_lightgbm_device_options(verbose: int = 1) -> list:
    """Tries fitting small LGB models with all possible device options."""

    X = np.random.random((100, 10))
    y = np.random.random(100)

    working_options = []
    for option in "cpu gpu cuda".split():
        model = LGBMRegressor(n_estimators=10, verbose=-1, device=option)
        try:
            model.fit(X, y)
            working_options.append(option)
        except Exception as e:
            if verbose:
                logger.warning(f"Your LightGBM installation can't use device={option}.")

    return working_options


def run_benchmarks(cpuid_cpu_info, cpu_num_cores, cpu_num_threads, ram_total_gb, cuda_gpu_info, libs_info):

    NREPS = 5

    """
    for dataset_size in ():
        for model in ():
            # test CPU version (all cores, physical cores?)

            # for GPUs: test on every unique GPU model (use least loaded device per model)
            # also test on all GPUs alltogether
    """

    params = dict(has_time=True, bootstrap_type="No", boosting_type="Plain", random_strength=0, loss_function="MultiRMSE", random_seed=RANDOM_SEED)

    model_cpu = cb.CatBoostRegressor(**params, task_type="CPU")

    model_gpu = cb.CatBoostRegressor(**params, task_type="GPU")

    X, y = prepare_dataset(dataset_name="synth_regression", dataset_size="small", random_seed=RANDOM_SEED)

    print(f"Libs: {libs_info}")

    t = timeit.Timer("model_cpu.fit(pool,silent = True)", globals=locals())

    print(f"CPU: {cpu_info['brand_raw']} ({cpu_info['count']} cores @ {cpu_info['hz_advertised_friendly']}), time={min(t.repeat(NREPS,1)):_.2f} sec.")

    if cuda_gpu_info:
        t = timeit.Timer("model_gpu.fit(pool,silent = True)", globals=locals())
        print(f"GPUs: {list(devices.keys())}, time={min(t.repeat(NREPS,1)):_.2f} sec.")


if __name__ == "__main__":
    run_benchmarks()
