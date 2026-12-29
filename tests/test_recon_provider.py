"""Tests for the pluggable ReconstructionProvider architecture, gRPC mock, and live PIMLab-2.0 integration."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
import pytest

from octsim.config import ReconConfig, get_preset
from octsim.io import (
    SimulationCancelled,
    load_dataset_h5,
    run_simulation,
    save_dataset_h5,
    save_dataset_npz,
)
from octsim.recon import (
    AlgorithmDescriptor,
    AlgorithmParam,
    FlowReconstructionResult,
    PimlabGrpcProvider,
    ProviderStatus,
    ProviderUnavailableError,
    ReconstructionProvider,
    create_provider,
    evaluate_flow_metrics,
    list_providers,
    register_provider,
)
from octsim.recon.providers._pimlab_proto import octlab_pb2 as pb
from octsim.recon.providers._pimlab_proto import octlab_pb2_grpc as pb_grpc
from octsim.recon.providers.pimlab_grpc import _decode_tensor, _encode_tensor


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_null_provider_and_3d_h5_npz_roundtrip(tmp_path):
    assert "none" in list_providers()
    assert "pimlab_grpc" in list_providers()

    cfg = get_preset("vascular_tree_3d_cscan")
    cfg.optics.n_alines = 48
    cfg.optics.n_y = 4
    cfg.source.n_k = 128
    cfg.engine.n_photons_per_aline = 64
    cfg.engine.max_scattering_order = 2
    cfg.engine.separate_ss_ms = True
    cfg.recon.provider = "none"

    res, _ = run_simulation(cfg)
    assert res.interferogram.shape == (4, 128, 48)
    assert res.complex_oct.shape == (4, 129, 48)
    assert res.flow_volume is None

    h5_path = save_dataset_h5(res, tmp_path / "cscan3d.h5")
    loaded = load_dataset_h5(h5_path)
    np.testing.assert_allclose(loaded.interferogram, res.interferogram)
    np.testing.assert_allclose(loaded.complex_oct, res.complex_oct)
    np.testing.assert_array_equal(loaded.gt_vessel_mask, res.gt_vessel_mask)
    assert loaded.flow_volume is None
    assert loaded.config.name == cfg.name
    assert loaded.ss_structure_db is not None
    assert loaded.ms_structure_db is not None

    npz_path = save_dataset_npz(res, tmp_path / "cscan3d.npz")
    data = np.load(npz_path)
    assert "interferogram" in data and "gt_velocity_mm_s" in data


def test_custom_registered_provider_and_h5_metadata_roundtrip(tmp_path):
    class _DummyProvider(ReconstructionProvider):
        provider_id = "test_dummy"
        display_name = "Test Dummy"

        def health(self, timeout: float = 2.0) -> ProviderStatus:
            return ProviderStatus(self.provider_id, self.display_name, True, "inmem", "1.0", 1, "OK")

        def list_algorithms(self, timeout: float = 5.0) -> list[AlgorithmDescriptor]:
            return [
                AlgorithmDescriptor(
                    id="amp_flow",
                    label="Amplitude Flow",
                    description="Returns normalized OCT magnitude",
                    parameters=[AlgorithmParam("gain", "Gain", "float", 1.0, 0.1, 10.0, 0.1)],
                    defaults={"gain": 1.0},
                )
            ]

        def reconstruct_bscan(
            self,
            complex_oct_2d: np.ndarray,
            *,
            algorithm: str,
            params=None,
            interferogram_2d=None,
            progress_cb=None,
            cancel_event=None,
        ) -> FlowReconstructionResult:
            gain = float((params or {}).get("gain", 1.0))
            if progress_cb:
                progress_cb(0.5, "Halfway")
            vals = (np.abs(complex_oct_2d) * gain).astype(np.float32)
            return FlowReconstructionResult(
                values=vals,
                algorithm=algorithm,
                label="Amplitude Flow",
                unit="0–1",
                signed=False,
                suggested_vmin=0.0,
                suggested_vmax=2.0,
                elapsed_ms=7,
                provider_id=self.provider_id,
                config={"gain": gain},
            )

    register_provider("test_dummy", lambda ep, t: _DummyProvider())
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 128
    cfg.optics.n_alines = 32
    cfg.engine.n_photons_per_aline = 32
    cfg.engine.max_scattering_order = 1
    cfg.recon.provider = "test_dummy"
    cfg.recon.flow_method = "amp_flow"
    cfg.recon.algorithm_params = {"gain": 2.0}

    res, _ = run_simulation(cfg)
    assert res.flow_volume is not None
    assert res.flow_provider == "test_dummy"
    assert res.flow_method == "amp_flow"
    assert res.flow_signed is False
    assert res.flow_unit == "0–1"
    assert res.flow_vmax == 2.0

    h5_path = save_dataset_h5(res, tmp_path / "dummy.h5")
    loaded = load_dataset_h5(h5_path)
    assert loaded.flow_volume is not None
    np.testing.assert_allclose(loaded.flow_volume, res.flow_volume)
    assert loaded.flow_provider == "test_dummy"
    assert loaded.flow_signed is False
    assert loaded.flow_unit == "0–1"
    assert loaded.flow_vmax == 2.0
    assert loaded.flow_config == res.flow_config == {"slices": [{"gain": 2.0}], "repeat_b": 1}
    with np.load(save_dataset_npz(res, tmp_path / "dummy.npz")) as data:
        assert json.loads(str(data["flow_config_json"])) == res.flow_config


def test_unreachable_pimlab_graceful_degradation():
    bad_cfg = ReconConfig(provider="pimlab_grpc", provider_endpoint="127.0.0.1:1", provider_timeout_s=1.0)
    with create_provider(bad_cfg) as prov:
        st = prov.health(timeout=0.5)
        assert st.connected is False
        with pytest.raises(ProviderUnavailableError):
            prov.list_algorithms(timeout=0.5)

    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 128
    cfg.optics.n_alines = 32
    cfg.engine.n_photons_per_aline = 32
    cfg.engine.max_scattering_order = 1
    cfg.recon.provider = "pimlab_grpc"
    cfg.recon.provider_endpoint = "127.0.0.1:1"
    cfg.recon.provider_timeout_s = 1.0

    res, _ = run_simulation(cfg, require_provider=False)
    assert res.flow_volume is None

    with pytest.raises(ProviderUnavailableError):
        run_simulation(cfg, require_provider=True)


class _MockServicer(pb_grpc.ReconstructionServiceServicer):
    def __init__(self) -> None:
        self.revision = "mock-v1"
        self.reconstruct_calls = 0
        self.create_session_calls = 0
        self.volume_calls = 0
        self.last_padded_shape: tuple[int, int] | None = None
        self.last_volume_header: dict | None = None
        self.sessions: dict[str, np.ndarray] = {}

    def GetSchema(self, request, context):
        return pb.GetSchemaResponse(
            schema_version="1.0.0",
            protocol_schema_json=json.dumps({"$defs": {"ArrayLayout": {}, "AlgorithmResultMeta": {}}}),
            algorithms_schema_json=json.dumps({"$defs": {"mock_pim": {}, "bm_mock": {}}}),
        )

    def Health(self, request, context):
        return pb.HealthResponse(
            health_json=json.dumps(
                {
                    "status": "SERVING",
                    "service": "octlab",
                    "version": "2.2.0-mock",
                    "schema_version": "1.0.0",
                    "algorithm_count": 2,
                    "active_sessions": len(self.sessions),
                    "max_sessions": 8,
                }
            )
        )

    def ListAlgorithms(self, request, context):
        return pb.ListAlgorithmsResponse(
            catalog_json=json.dumps(
                {
                    "schema_version": "1.0.0",
                    "revision": self.revision,
                    "algorithms": [
                        {
                            "id": "mock_pim",
                            "label": "Mock PIM",
                            "description": "Returns mean-normalized real part",
                            "multi_bscan": False,
                            "parameters": [
                                {
                                    "key": "motion",
                                    "label": "Motion correction",
                                    "kind": "choice",
                                    "default": "common",
                                    "min_val": None,
                                    "max_val": None,
                                    "step_val": None,
                                    "choices": {"raw": "Raw", "common": "Common"},
                                    "tip": "",
                                },
                                {
                                    "key": "scale",
                                    "label": "Scale",
                                    "kind": "float",
                                    "default": 1.0,
                                    "min_val": 0.1,
                                    "max_val": 5.0,
                                    "step_val": 0.1,
                                    "choices": {},
                                    "tip": "",
                                },
                            ],
                            "defaults": {"motion": "common", "scale": 1.0},
                        },
                        {
                            "id": "bm_mock",
                            "label": "Mock BM-OCTA",
                            "description": "Variance across repeated B-scans",
                            "multi_bscan": True,
                            "parameters": [
                                {
                                    "key": "sz",
                                    "label": "Smooth z",
                                    "kind": "float",
                                    "default": 1.0,
                                    "min_val": 0.0,
                                    "max_val": 10.0,
                                    "step_val": 0.5,
                                    "choices": {},
                                    "tip": "",
                                }
                            ],
                            "defaults": {"sz": 1.0},
                        },
                    ],
                    "groups": {"all-core": ["mock_pim"], "all-bm": ["bm_mock"]},
                }
            )
        )

    def CreateSession(self, request, context):
        self.create_session_calls += 1
        arr = _decode_tensor(request.data)
        self.last_padded_shape = arr.shape
        sid = f"sess-{self.create_session_calls}"
        self.sessions[sid] = arr
        meta = {
            "name": "mock",
            "lines": arr.shape[1],
            "w": arr.shape[1] - 7,
            "h": arr.shape[0],
            "x0": 0,
            "z0": 0,
            "stride": 1,
            "offset": 0,
            "step": 1,
            "dx": 1,
            "norm": 1.0,
            "core": [0, 0, arr.shape[1] - 7, arr.shape[0]],
        }
        return pb.CreateSessionResponse(session_id=sid, meta_json=json.dumps(meta))

    def DeleteSession(self, request, context):
        return pb.DeleteSessionResponse(deleted=self.sessions.pop(request.session_id, None) is not None)

    def ReconstructStream(self, request, context):
        self.reconstruct_calls += 1
        if request.WhichOneof("input") == "session_id":
            arr = self.sessions.get(request.session_id)
            if arr is None:
                context.abort(grpc.StatusCode.NOT_FOUND, "Missing session")
        else:
            arr = _decode_tensor(request.data)
            self.last_padded_shape = arr.shape
        req_meta = json.loads(request.request_json)
        alg = req_meta["algorithms"][0]
        params = dict(alg.get("params") or {})
        scale = float(params.get("scale", 1.0))
        yield pb.ReconstructEvent(
            progress_json=json.dumps(
                {"alg": alg["alg"], "tag": alg.get("tag", alg["alg"]), "fraction": 0.5, "message": "half"}
            )
        )
        out = (np.real(arr[:, :-7]) * scale).astype(np.float32)
        res_meta = {
            "alg": alg["alg"],
            "label": "Mock PIM",
            "tag": alg.get("tag", alg["alg"]),
            "unit": "response",
            "signed": True,
            "suggested_vmin": -1.0,
            "suggested_vmax": 1.0,
            "elapsed_ms": 5,
            "cached": False,
            "config": params,
            "metrics": None,
            "error": "",
        }
        yield pb.ReconstructEvent(
            result=pb.TensorResult(meta_json=json.dumps(res_meta), tensor=_encode_tensor(out))
        )
        yield pb.ReconstructEvent(total_elapsed_ms=5)

    def ReconstructVolume(self, request_iterator, context):
        self.volume_calls += 1
        header = None
        buckets: dict[int, dict[int, np.ndarray]] = {}
        for chunk in request_iterator:
            which = chunk.WhichOneof("payload")
            if which == "header_json":
                header = json.loads(chunk.header_json)
                self.last_volume_header = header
                continue
            fr = chunk.frame
            arr = _decode_tensor(fr.data)
            bkt = buckets.setdefault(int(fr.y_index), {})
            bkt[int(fr.repeat_index)] = arr
            repeat_b = int(header.get("repeat_b", 1))
            if len(bkt) == repeat_b:
                alg = header["algorithms"][0]
                params = dict(alg.get("params") or {})
                stack = np.stack([bkt[k] for k in sorted(bkt)], axis=0)
                if alg["alg"] == "bm_mock":
                    out = np.std(np.abs(stack[:, :, :-7]), axis=0).astype(np.float32)
                    signed = False
                    vmin, vmax = 0.0, 1.0
                else:
                    scale = float(params.get("scale", 1.0))
                    out = (np.real(stack[0, :, :-7]) * scale).astype(np.float32)
                    signed = True
                    vmin, vmax = -1.0, 1.0
                yield pb.VolumeEvent(
                    progress_json=json.dumps(
                        {
                            "alg": "volume",
                            "tag": f"y={fr.y_index}",
                            "fraction": (int(fr.y_index) + 1) / max(int(header.get("total_y", 1)), 1),
                            "message": f"slice {fr.y_index}",
                        }
                    )
                )
                res_meta = {
                    "alg": alg["alg"],
                    "label": alg["alg"],
                    "tag": alg.get("tag", alg["alg"]),
                    "unit": "response",
                    "signed": signed,
                    "suggested_vmin": vmin,
                    "suggested_vmax": vmax,
                    "elapsed_ms": 4,
                    "cached": False,
                    "config": params,
                    "metrics": None,
                    "error": "",
                }
                yield pb.VolumeEvent(
                    slice=pb.VolumeSliceResult(
                        y_index=int(fr.y_index),
                        slice_meta_json=json.dumps({"y_index": int(fr.y_index), "repeat_count": repeat_b}),
                        results=[pb.TensorResult(meta_json=json.dumps(res_meta), tensor=_encode_tensor(out))],
                    )
                )
        yield pb.VolumeEvent(total_elapsed_ms=10)


def test_pimlab_grpc_mock_padding_session_stream_and_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr("octsim.recon.result_cache.cache_directory", lambda: tmp_path)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    servicer = _MockServicer()
    pb_grpc.add_ReconstructionServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        with PimlabGrpcProvider(f"127.0.0.1:{port}", timeout_s=10.0) as prov:
            sch = prov.get_schema()
            assert sch["schema_version"] == "1.0.0"
            assert "ArrayLayout" in sch["protocol_schema"]["$defs"]

            st = prov.health()
            assert st.connected is True and st.version == "2.2.0-mock" and st.schema_version == "1.0.0"
            algs = prov.list_algorithms()
            assert [a.id for a in algs] == ["mock_pim", "bm_mock"]
            assert algs[0].multi_bscan is False and algs[1].multi_bscan is True

            # Small width (32 < 128) is padded transparently and cropped back to (64, 32)
            rng = np.random.default_rng(7)
            bscan = (rng.standard_normal((64, 32)) + 1j * rng.standard_normal((64, 32))).astype(np.complex64)
            events: list[float] = []
            with pytest.raises(ValueError, match="unknown_extra_key"):
                prov.reconstruct_bscan(bscan, algorithm="mock_pim", params={"unknown_extra_key": 123})
            r1 = prov.reconstruct_bscan(
                bscan,
                algorithm="mock_pim",
                params={"scale": 2.0, "motion": "off"},
                progress_cb=lambda f, m: events.append(f),
            )
            assert servicer.last_padded_shape == (64, 128)
            assert r1.values.shape == (64, 32)
            assert r1.config == {"scale": 2.0, "motion": "raw"}
            assert 0.5 in events

            with PimlabGrpcProvider(f"127.0.0.1:{port}") as reopened:
                hit = reopened.reconstruct_bscan(bscan.copy(), algorithm="mock_pim", params={"motion": "raw", "scale": 2.0})
                assert hit.cached and hit.config == r1.config and hit.unit == r1.unit
                np.testing.assert_array_equal(hit.values, r1.values)
                assert servicer.reconstruct_calls == 1
            # A different parameter set reuses the session but requires another reconstruction.
            r2 = prov.reconstruct_bscan(bscan, algorithm="mock_pim", params={"scale": 0.5})
            assert servicer.create_session_calls == 1
            assert servicer.reconstruct_calls == 2
            servicer.revision = "mock-v2"
            assert not prov.reconstruct_bscan(bscan, algorithm="mock_pim", params={"scale": 0.5}).cached
            assert servicer.reconstruct_calls == 3
            np.testing.assert_allclose(r2.values, 0.25 * r1.values, rtol=1e-5, atol=1e-5)

            # 3D C-scan volume streaming via ReconstructVolume (repeat_b=1)
            vol = np.stack([bscan, bscan * 1.1, bscan * 0.9], axis=0)
            vol_res = prov.reconstruct_volume(vol, algorithm="mock_pim", params={"scale": 1.0})
            assert vol_res is not None and vol_res.values.shape == (3, 64, 32)
            hit = prov.reconstruct_volume(vol.copy(), algorithm="mock_pim", params={"scale": 1.0})
            assert hit.cached
            np.testing.assert_array_equal(hit.values, vol_res.values)
            assert servicer.volume_calls == 1
            assert servicer.last_volume_header is not None and servicer.last_volume_header["repeat_b"] == 1

            # BM-scan OCTA volume streaming via ReconstructVolume (repeat_b=3, multi_bscan=True)
            assert len(vol_res.config["slices"]) == 3
            for mode, repeats in [("cscan_3d", 1), ("bm_scan_octa", 2), ("bscan_doppler", 3)]:
                with pytest.raises(ValueError, match="complete groups"):
                    prov.reconstruct_volume(vol, algorithm="bm_mock", scan_mode=mode, n_bscan_repeats=repeats)
            bm_res = prov.reconstruct_volume(
                vol, algorithm="bm_mock", params={"sz": 1.5}, scan_mode="bm_scan_octa", n_bscan_repeats=3
            )
            assert bm_res is not None and bm_res.values.shape == (1, 64, 32)
            assert bm_res.signed is False
            assert servicer.last_volume_header["repeat_b"] == 3
            assert servicer.last_volume_header["bm_octa"] == {"sz": 1.5}
            np.testing.assert_allclose(bm_res.values[0], np.std(np.abs(vol), axis=0))
            hit = prov.reconstruct_volume(vol, algorithm="bm_mock", params={"sz": 1.5},
                                          scan_mode="bm_scan_octa", n_bscan_repeats=3)
            assert hit.cached and servicer.volume_calls == 2
            vol[-1, -1, -1] += 1
            assert not prov.reconstruct_volume(vol, algorithm="mock_pim", params={"scale": 1.0}).cached
            assert servicer.volume_calls == 3
            prov.clear_cache()
            assert not prov.reconstruct_bscan(bscan, algorithm="mock_pim", params={"scale": 0.5}).cached
            prov.set_result_cache_limit(0)
            assert not prov.reconstruct_bscan(bscan, algorithm="mock_pim", params={"scale": 0.5}).cached

            cancel = threading.Event()
            cancel.set()
            with pytest.raises(SimulationCancelled.__bases__[0]):
                prov.reconstruct_volume(vol, algorithm="mock_pim", cancel_event=cancel)
    finally:
        server.stop(grace=0)


PIMLAB_PY = Path(__file__).resolve().parents[2] / "OCTLAB/.venv/bin/python"
PIMLAB_CLI = Path(__file__).resolve().parents[2] / "OCTLAB/octlab.py"


@pytest.mark.skipif(not (PIMLAB_PY.exists() and PIMLAB_CLI.exists()), reason="Local PIMLab-2.0 venv not installed")
def test_live_pimlab_grpc_end_to_end_reconstruction(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr("octsim.recon.result_cache.cache_directory", lambda: tmp_path / "cache")
    flags = tmp_path / "octlab" / "algorithms.json"
    flags.parent.mkdir()
    published = ("psm", "pim", "dls_pim", "pim_cnn", "uni_pim_cnn", "decorrelation", "bm_complex_decorr", "head")
    flags.write_text(json.dumps(dict.fromkeys(published, "stable")))
    port = _find_free_port()
    proc = subprocess.Popen(
        [str(PIMLAB_PY), str(PIMLAB_CLI), "serve", "--host", "127.0.0.1", "--port", str(port), "--workers", "2"],
        cwd=str(PIMLAB_CLI.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        with PimlabGrpcProvider(f"127.0.0.1:{port}", timeout_s=60.0) as prov:
            # Wait for server readiness
            deadline = time.monotonic() + 20.0
            status = None
            while time.monotonic() < deadline:
                status = prov.health(timeout=1.0)
                if status.connected:
                    break
                time.sleep(0.2)
            assert status is not None and status.connected, f"OCTLAB server did not start: {status}"
            assert status.schema_version

            schema = prov.get_schema(timeout=5.0)
            assert schema["schema_version"] == status.schema_version
            assert "AlgorithmResultMeta" in schema["protocol_schema"]["$defs"]

            algs = prov.list_algorithms(timeout=5.0)
            alg_ids = {a.id for a in algs}
            assert alg_ids == set(published)
            assert all(a.description.strip() for a in algs)
            for expected in ("pim", "dls_pim", "uni_pim_cnn", "decorrelation", "bm_complex_decorr"):
                assert expected in alg_ids

            # Simulate authentic tilted Doppler vessel B-scan in octsim
            cfg = get_preset("doppler_tilted_vessels")
            cfg.optics.scan_mode = "bscan_doppler"
            cfg.optics.n_y = 1
            cfg.optics.n_alines = 256
            cfg.engine.max_scattering_order = 1
            cfg.engine.include_fresnel_interfaces = False
            cfg.source.snr_db = 45.0
            cfg.recon.provider = "none"
            cfg.engine.separate_ss_ms = True
            # P0 advanced diffusion only between B-scans. Keep the original
            # algorithm thresholds on that same single-frame physical standard.
            baseline = cfg.model_copy(deep=True)
            baseline.flow.diffusion_um2_s = 0.0
            res, phantom = run_simulation(baseline)
            gt = res.ground_truth_for_bscan(0)
            c2d = res.complex_oct[0]

            # P1 also advances Brownian motion within a B-scan. Keep the same
            # realized scatterers, detector seed and signed velocity truth.
            moving, _ = run_simulation(cfg, phantom=phantom)
            np.testing.assert_array_equal(moving.gt_velocity_mm_s, res.gt_velocity_mm_s)
            np.testing.assert_array_equal(moving.e_ss[..., 0], res.e_ss[..., 0])
            assert not np.array_equal(moving.complex_oct, res.complex_oct)

            # Outsource flow reconstruction to live OCTLAB / PIMLab-2.0 gRPC service
            for alg, min_auc, min_sign in (
                ("psm", 0.72, 0.90),
                ("pim", 0.80, 0.90),
                ("dls_pim", 0.74, 0.95),
                ("pim_cnn", 0.78, 0.90),
                ("uni_pim_cnn", 0.82, 0.90),
            ):
                fres = prov.reconstruct_bscan(c2d, algorithm=alg, params={"motion": "common"})
                assert fres.values.shape == c2d.shape
                assert fres.provider_id == "pimlab_grpc"
                assert np.isfinite(fres.values[:, :-7]).all() and np.isnan(fres.values[:, -7:]).all()
                metrics = evaluate_flow_metrics(fres.values, gt, signed=fres.signed)
                assert metrics["roc_auc"] > min_auc, f"{alg} AUC too low: {metrics}"
                assert metrics["sign_accuracy"] > min_sign, f"{alg} sign acc too low: {metrics}"

                # Diffusion broadens the Doppler spectrum. Require the reconstructed
                # signs to agree independently in both strong-flow directions.
                noisy = prov.reconstruct_bscan(moving.complex_oct[0], algorithm=alg, params={"motion": "common"})
                assert not noisy.cached
                for direction in (-1, 1):
                    core = gt["vessel_mask"] & (direction * gt["expected_phase_shift_rad"] > 0.5)
                    assert core.sum() > 100
                    assert np.mean(direction * noisy.values[core] > 0) > 0.90, alg

            ramp = np.tile(np.exp(0.2j * np.arange(160)), (32, 1))
            guarded = prov.reconstruct_bscan(ramp, algorithm="psm", params=dict(motion="guard", gap=5, radius=20, pull=3))
            assert [guarded.config[k] for k in ("gap", "radius", "pull")] == [5, 20, 3]
            raw = prov.reconstruct_bscan(ramp, algorithm="psm", params=dict(motion="raw", lag=4, sx=0, sz=0))
            np.testing.assert_allclose(raw.values[:, :-7], .8, atol=1e-6)
            assert np.isnan(raw.values[:, -7:]).all()
            # Also verify live bidirectional ReconstructVolume (3D C-scan, 2 slices)
            vol2 = np.stack([c2d, c2d], axis=0)
            vres = prov.reconstruct_volume(vol2, algorithm="pim", params={"motion": "common"}, scan_mode="cscan_3d")
            assert vres is not None and vres.values.shape == vol2.shape
            assert np.isfinite(vres.values[..., :-7]).all() and np.isnan(vres.values[..., -7:]).all()

            bm = prov.reconstruct_volume(vol2, algorithm="bm_complex_decorr",
                                         scan_mode="bm_scan_octa", n_bscan_repeats=2)
            assert bm is not None and bm.values.shape == vol2[:1].shape
            assert np.all(bm.values[..., :-7] == 0) and np.isnan(bm.values[..., -7:]).all()
            assert prov.reconstruct_bscan(c2d, algorithm="pim", params={"motion": "common"}).cached
            head = prov.reconstruct_bscan(c2d[:, :160], algorithm="head")
            assert np.isfinite(head.values).sum() == 20 * len(c2d)
            assert np.isfinite(head.values[:, ::8]).all()
            flags.write_text("{}")
            with pytest.raises(ProviderUnavailableError, match="not published"):
                prov.reconstruct_bscan(c2d, algorithm="pim", params={"motion": "common"})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_default_tensor_order():
    field = np.arange(12, dtype=np.float32).reshape(3, 4)
    tensor = _encode_tensor(field)
    layout = json.loads(tensor.layout_json)
    del layout["order"], layout["byteorder"]
    tensor.layout_json = json.dumps(layout)
    np.testing.assert_array_equal(_decode_tensor(tensor), field)


def test_offline_psm_fallback_and_endpoint_normalization():
    from octsim.recon import compute_psm_fallback
    from octsim.recon.providers.pimlab_grpc import _normalize_endpoint

    assert _normalize_endpoint("grpc://127.0.0.1:50051/") == "127.0.0.1:50051"
    assert _normalize_endpoint("http://localhost:50051") == "localhost:50051"
    assert _normalize_endpoint("HTTPS://host:1234/") == "host:1234"
    assert _normalize_endpoint("unix:///tmp/pimlab.sock") == "unix:///tmp/pimlab.sock"
    assert _normalize_endpoint("  ") == "127.0.0.1:50051"

    # A single line has no valid phase pair
    tiny = np.ones((1, 16, 1), dtype=np.complex64)
    r_tiny = compute_psm_fallback(tiny)
    assert r_tiny.values.shape == (1, 16, 1)
    assert r_tiny.values.dtype == np.float32
    assert np.isnan(r_tiny.values).all()

    # 2D & 3D synthetic complex fields with progressive phase ramp produce expected sign
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 128
    cfg.optics.n_alines = 48
    cfg.engine.n_photons_per_aline = 48
    cfg.engine.max_scattering_order = 1
    cfg.recon.provider = "none"
    res, _ = run_simulation(cfg)

    r3 = compute_psm_fallback(res.complex_oct)
    assert r3.values.shape == res.complex_oct.shape
    assert r3.values.dtype == np.float32
    assert r3.provider_id == "local_psm"
    assert r3.algorithm == "psm"
    assert r3.signed is True
    assert np.isfinite(r3.values[..., :-1]).all() and np.isnan(r3.values[..., -1]).all()
    assert float(np.nanmax(np.abs(r3.values))) > 0.05

    r2 = compute_psm_fallback(res.complex_oct[0])
    assert r2.values.shape == res.complex_oct[0].shape
    np.testing.assert_allclose(r2.values, r3.values[0])
