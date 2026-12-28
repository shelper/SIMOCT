"""Command-line interface for octsim."""

from __future__ import annotations

import argparse
from pathlib import Path

from octsim.config import ReconConfig, SimulationConfig, get_preset, list_presets
from octsim.recon import create_provider, evaluate_flow_metrics, list_providers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="octsim", description="Physics-based OCT/Doppler/OCTA simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("presets", help="List built-in simulation presets")

    p_info = sub.add_parser("recon-info", help="Check reconstruction service provider health and algorithms")
    p_info.add_argument("--provider", default="pimlab_grpc", choices=list_providers())
    p_info.add_argument("--endpoint", default="127.0.0.1:50051")

    p_run = sub.add_parser("run", help="Run a simulation from YAML config or preset")
    p_run.add_argument("config", nargs="?", help="Path to YAML/JSON config file")
    p_run.add_argument("--preset", help="Built-in preset name")
    p_run.add_argument("-o", "--output", default="output.h5", help="Output dataset path (.h5 or .npz)")
    p_run.add_argument("--photons", type=int, help="Override n_photons_per_aline")
    p_run.add_argument("--provider", help="Override reconstruction provider (e.g. pimlab_grpc, none)")
    p_run.add_argument("--endpoint", help="Override reconstruction provider endpoint (e.g. 127.0.0.1:50051)")
    p_run.add_argument("--alg", help="Override reconstruction algorithm id (e.g. dls_pim, pim, uni_pim_cnn)")

    sub.add_parser("gui", help="Launch interactive PySide6 + pyqtgraph workbench")

    args = parser.parse_args(argv)

    if args.cmd == "presets":
        for name in list_presets():
            print(name)
        return 0

    if args.cmd == "recon-info":
        cfg = ReconConfig(provider=args.provider, provider_endpoint=args.endpoint)
        with create_provider(cfg) as prov:
            st = prov.health(timeout=2.0)
            print(f"Provider: {st.name} ({st.provider_id})")
            print(f"Endpoint: {st.endpoint or '(local)'}")
            print(f"Connected: {st.connected}  Version: {st.version or '-'}  Detail: {st.detail}")
            if st.connected and st.provider_id != "none":
                algs = prov.list_algorithms(timeout=5.0)
                print(f"Algorithms ({len(algs)}):")
                for a in algs:
                    print(f"  {a.id:18s} {a.label:28s} {a.description}")
        return 0

    if args.cmd == "gui":
        from octsim.gui.app import main as gui_main

        return gui_main()

    if args.cmd == "run":
        from octsim.io import run_simulation, save_dataset_h5, save_dataset_npz

        if args.preset:
            cfg = get_preset(args.preset)
        elif args.config:
            p = Path(args.config)
            cfg = SimulationConfig.from_json(p) if p.suffix.lower() == ".json" else SimulationConfig.from_yaml(p)
        else:
            cfg = get_preset("doppler_tilted_vessels")

        if args.photons is not None:
            cfg.engine.n_photons_per_aline = args.photons
        if args.provider is not None:
            cfg.recon.provider = args.provider
        if args.endpoint is not None:
            cfg.recon.provider_endpoint = args.endpoint
        if args.alg is not None:
            cfg.recon.flow_method = args.alg

        def _prog(f: float, msg: str) -> None:
            print(f"[{100 * f:5.1f}%] {msg}", flush=True)

        result, _ = run_simulation(cfg, progress_cb=_prog)
        out = Path(args.output)
        if out.suffix.lower() == ".npz":
            save_dataset_npz(result, out)
        else:
            save_dataset_h5(result, out)

        print(f"Saved dataset to {out} ({result.elapsed_s:.2f} s)")
        if result.flow_volume is not None:
            config = result.flow_config or {}
            resolved = config.get("slices", [config])[0]
            interval = None
            if result.flow_unit == "rad / B-scan":
                interval = (result.t_s[1, 0] - result.t_s[0, 0]) * cfg.optics.scan_rate_hz
            metrics = evaluate_flow_metrics(
                result.flow_volume[0],
                result.ground_truth_for_bscan(0),
                signed=result.flow_signed,
                unit=result.flow_unit,
                lag=int(resolved.get("lag", 1)),
                repeat_interval_lines=interval,
            )
            print(f"B-scan 0 flow metrics ({result.flow_provider}/{result.flow_method}):", {k: round(v, 4) for k, v in metrics.items()})
        else:
            print("No flow reconstruction (provider disabled or unavailable).")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
