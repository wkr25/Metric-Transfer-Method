import argparse
import json
from pathlib import Path

import numpy as np


def inspect(path):
    data = np.load(path)
    info = {"path": str(path), "keys": list(data.keys())}
    for key in data.keys():
        arr = data[key]
        info[key] = {"shape": arr.shape, "dtype": str(arr.dtype)}
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    for p in args.paths:
        print(json.dumps(inspect(Path(p)), indent=2))


if __name__ == "__main__":
    main()

