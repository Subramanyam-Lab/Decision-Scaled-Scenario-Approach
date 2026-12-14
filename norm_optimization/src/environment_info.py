"""Record software versions and machine information to results/environment.json."""
import json
import os
import platform

import matplotlib
import numpy
import pandas
import scipy

HERE = os.path.dirname(os.path.abspath(__file__))


def _linux_field(path, key):
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


info = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
        "pandas": pandas.__version__, "matplotlib": matplotlib.__version__,
        "platform": platform.platform(), "cpu_model": _linux_field("/proc/cpuinfo", "model name"),
        "memory_total": _linux_field("/proc/meminfo", "MemTotal"), "cpu_count": os.cpu_count()}
with open(os.path.join(HERE, "..", "results", "environment.json"), "w") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info, indent=2))
