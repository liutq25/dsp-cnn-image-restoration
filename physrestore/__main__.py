"""Restore one photo using a verified compact model on CPU or GPU."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .prepare import load
from .predict import restore, load_model
from .train import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=(*ARMS, "screen-native", "screen-rgb", "screen-guarded"),
                        default="phys-restormer")
    parser.add_argument("--mode", choices=("auto", "screen", "flicker", "periodic"), default="screen")
    parser.add_argument("--fit-periodic", action="store_true", help="Fit colour stripes before the chosen head")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".png":
        parser.error("Provide a different .png path to keep your input intact.")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    try:
        model = load_model(args.backend, args.device)
        result, info = restore(model, load(args.input).astype(np.float32)/255, args.mode,
                               fit_periodic=args.fit_periodic)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite prediction")
        ok, encoded = cv2.imencode(".png", np.rint(result[..., ::-1]*255).astype(np.uint8))
        if not ok:
            raise ValueError("PNG encoding failed")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(encoded.tobytes())
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(info, backend=args.backend, device=args.device, output=str(args.output),
                          fit_periodic=args.fit_periodic or args.mode == "periodic")))


if __name__ == "__main__":
    main()
