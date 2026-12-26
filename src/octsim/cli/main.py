"""Command-line interface for octsim."""

from __future__ import annotations

import argparse
from pathlib import Path

from octsim.config import SimulationConfig, get_preset, list_presets
from octsim.io import run_simulation, save_dataset_h5, save_dataset_npz
from octsim.recon import compute_flow_preview, evaluate_flow_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="octsim", description="Physics-based OCT/Doppler/OCTA simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("presets", help="List built-in simulation presets")

    p_run = sub.add_parser("run", help="Run a simulation from YAML config or preset")
    p_run.add_argument("config", nargs="?", help="Path to YAML/JSON config file")
    p_run.add_argument("--preset", help="Built-in preset name")
    p_run.add_argument("-o", "--output", default="output.h5", help="Output dataset path (.h5 or .npz)")
    p_run.add_argument("--photons", type=int, help="Override n_photons_per_aline")

    sub.add_parser("gui", help="Launch interactive PySide6 + pyqtgraph workbench")

    args = parser.parse_args(argv)

    if args.cmd == "presets":
        for name in list_presets():
            print(name)
        return 0

    if args.cmd == "gui":
        from octsim.gui.app import main as gui_main

        return gui_main()

    if args.cmd == "run":
        if args.preset:
            cfg = get_preset(args.preset)
        elif args.config:
            p = Path(args.config)
            cfg = SimulationConfig.from_json(p) if p.suffix.lower() == ".json" else SimulationConfig.from_yaml(p)
        else:
            cfg = get_preset("doppler_tilted_vessels")

        if args.photons is not None:
            cfg.engine.n_photons_per_aline = args.photons

        def _prog(f: float, msg: str) -> None:
            print(f"[{100 * f:5.1f}%] {msg}", flush=True)

        result, _ = run_simulation(cfg, progress_cb=_prog)
        out = Path(args.output)
        if out.suffix.lower() == ".npz":
            save_dataset_npz(result, out)
        else:
            save_dataset_h5(result, out)

        flow = compute_flow_preview(result.complex_oct, cfg.recon)
        metrics = evaluate_flow_metrics(flow, result.ground_truth_for_bscan(0), signed=(cfg.recon.flow_method != "octa"))
        print(f"Saved dataset to {out} ({result.elapsed_s:.2f} s)")
        print("B-scan 0 flow metrics:", {k: round(v, 4) for k, v in metrics.items()})
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
