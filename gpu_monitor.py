import time
import psutil
import threading
import numpy as np

from ml_perf_test import *


class UtilizationMonitor:
    def __init__(
        self,
        sleep_interval_seconds: float = 1.0,
        gpu_ids: list = [],
    ):

        self.cpu_utilizaton = []
        self.cpu_clocks = []

        self.own_ram_used = []
        self.total_ram_used = []
        self.total_ram_free = []

        self.mean_gpu_ram_free = []
        self.mean_gpu_ram_used = []

        self.mean_gpu_clocks = []
        self.mean_gpu_utilizaton = []

        self.mean_gpu_power_draw = []
        self.mean_gpu_temp = []

        self.gpu_ids = gpu_ids
        self.sleep_interval_seconds = sleep_interval_seconds
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self.query_utilization)

    def query_utilization(self):
        """Monitors CPU load %, clocks, RAM free/used.
        Also per-gpu: load %, RAM free/used, temp, clocks, wattage"""

        while not self.stop_flag.is_set():

            time.sleep(self.sleep_interval_seconds)

            # CPU
            self.cpu_utilizaton.append(psutil.cpu_percent(percpu=False))
            self.cpu_clocks.append(psutil.cpu_freq(percpu=False).current)

            # RAM
            self.own_ram_used.append(get_own_memory_usage())
            mem = psutil.virtual_memory()
            self.total_ram_used.append(mem.used)
            self.total_ram_free.append(mem.free)

            # GPU

            gpu_stats = get_nvidia_smi_info(include_stats=True)

            total_gpu_ram_free = 0.0
            total_gpu_ram_used = 0.0

            total_gpu_clocks = 0.0
            total_gpu_utilizaton = 0.0

            total_gpu_power_draw = 0.0
            total_gpu_temp = 0.0

            n = 0

            for gpu_info in gpu_stats.get("gpu", []):
                gpu_id = int(gpu_info.get("gpu_module_id"))
                if self.gpu_ids and gpu_id not in self.gpu_ids:
                    continue

                fb_memory_usage = gpu_info.get("fb_memory_usage", {})
                total_gpu_ram_free += to_float(fb_memory_usage.get("free").replace(" MiB", ""))
                total_gpu_ram_used += to_float(fb_memory_usage.get("used").replace(" MiB", ""))

                utilization = gpu_info.get("utilization", {})
                total_gpu_utilizaton += to_float(utilization.get("gpu_util").replace(" %", ""))

                temperature = gpu_info.get("temperature", {})
                total_gpu_temp += to_float(temperature.get("gpu_temp").replace(" C", ""))

                power_readings = gpu_info.get("power_readings", {})
                total_gpu_power_draw += to_float(power_readings.get("power_draw").replace(" W", ""))

                clocks = gpu_info.get("clocks", {})
                total_gpu_clocks += to_float(clocks.get("sm_clock").replace(" MHz", ""))

                n += 1

            if n:
                self.mean_gpu_ram_free.append(total_gpu_ram_free / n)
                self.mean_gpu_ram_used.append(total_gpu_ram_used / n)

                self.mean_gpu_clocks.append(total_gpu_clocks / n)
                self.mean_gpu_utilizaton.append(total_gpu_utilizaton / n)

                self.mean_gpu_power_draw.append(total_gpu_power_draw / n)
                self.mean_gpu_temp.append(total_gpu_temp / n)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        self.thread.join()

    def get_average_utilization(self, ndigits: int = 3):
        if self.cpu_utilizaton:
            return dict(
                cpu_utilizaton_percent=round(np.mean(self.cpu_utilizaton), ndigits),
                cpu_clocks_mhz=round(np.mean(self.cpu_clocks), ndigits),
                own_ram_used_gb=round(np.mean(self.own_ram_used), ndigits),
                total_ram_used_gb=round(np.mean(self.total_ram_used) / 1024**3, ndigits),
                total_ram_free_gb=round(np.mean(self.total_ram_free) / 1024**3, ndigits),
                gpu_ram_free_gb=round(np.mean(self.mean_gpu_ram_free) / 1024, ndigits),
                gpu_ram_used_gb=round(np.mean(self.mean_gpu_ram_used) / 1024, ndigits),
                gpu_clocks_mhz=round(np.mean(self.mean_gpu_clocks), ndigits),
                gpu_utilizaton_percent=round(np.mean(self.mean_gpu_utilizaton), ndigits),
                gpu_power_draw_watt=round(np.mean(self.mean_gpu_power_draw), ndigits),
                gpu_temp_celsius=round(np.mean(self.mean_gpu_temp), ndigits),
            )
        else:
            return dict(
                cpu_utilizaton_percent=None,
                cpu_clocks_mhz=None,
                own_ram_used_gb=None,
                total_ram_used_gb=None,
                total_ram_free_gb=None,
                gpu_ram_free_gb=None,
                gpu_ram_used_gb=None,
                gpu_clocks_mhz=None,
                gpu_utilizaton_percent=None,
                gpu_power_draw_watt=None,
                gpu_temp_celsius=None,
            )


def benchmark():
    # Placeholder for the actual benchmark
    print("Benchmarking...")
    time.sleep(5)  # Simulate a 5-second benchmark
    print("Benchmark complete.")


def main():
    monitor = UtilizationMonitor(gpu_ids=[0])
    monitor.start()

    # Start the benchmark in the main thread
    benchmark()

    # Stop the GPU utilization monitoring thread
    monitor.stop()

    # Report average GPU utilization
    avg_utilization = monitor.get_average_utilization()
    print(f"Average hardware Utilization: {avg_utilization}")


if __name__ == "__main__":
    main()
