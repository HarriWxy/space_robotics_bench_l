"""Render disjoint ranges of one scripted trajectory in independent Kit processes."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from srb.cli.commands.agent_snapshot_render import snapshot_history_frames
from srb.cli.commands.agent_snapshot_settings import PatchInput


def _frame_boundaries(count: int, workers: int, warmup: int) -> list[int]:
    # Every later worker replays history. Give the first worker that many
    # extra output frames, then split the remainder evenly across all workers.
    extra = min(snapshot_history_frames(warmup), count - workers)
    return [0, *(extra + i * (count - extra) // workers for i in range(1, workers + 1))]


def _worker_options(
    argv: list[str],
    *,
    patch_manifest: Path | None = None,
    patch_inputs: Sequence[PatchInput] = (),
) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--parallel-gpus", nargs="+", type=int)
    parser.add_argument("--output")
    parser.add_argument("--device")
    parser.add_argument("--overwrite", action="store_true")
    if patch_manifest is not None:
        parser.add_argument("--ground-patch-config")
        parser.add_argument("--measured-ground-patch", action="append")
        parser.add_argument("--no-measured-ground", action="store_true")
    _, worker_options = parser.parse_known_args(argv)
    if patch_manifest is not None:
        # Freeze resolved paths and colour overrides even for an empty selection.
        # The normal YAML can change while the GPU workers are starting up.
        patch_manifest.write_text(
            json.dumps({"patches": [p.model_dump() for p in patch_inputs]}),
            encoding="utf-8",
        )
        worker_options.append(f"--ground-patch-config={patch_manifest}")
    return worker_options


def _terminate_workers(processes) -> None:
    # A failed Kit process may have exited before its helpers.
    for process in processes:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for process in processes:
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(0, deadline - time.monotonic()))
    for process in processes:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _run_workers(shards, options: list[str]) -> None:
    script = Path(__file__).resolve().parents[3] / "collect_dog_pose_dataset.py"
    processes = {}
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        for gpu, start, stop_frame, directory in shards:
            print(f"GPU {gpu}: frames [{start}, {stop_frame})", flush=True)
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    *options,
                    "--worker-frame-range",
                    str(start),
                    str(stop_frame),
                    "--device",
                    f"cuda:{gpu}",
                    "--output",
                    str(directory),
                ],
                start_new_session=True,
                env=env,
            )
            processes[process] = gpu
        while processes:
            for process, gpu in list(processes.items()):
                status = process.poll()
                if status is None:
                    continue
                if status:
                    raise RuntimeError(
                        f"Capture on GPU {gpu} exited with status {status}"
                    )
                del processes[process]
            if processes:
                time.sleep(0.2)
    finally:
        try:
            _terminate_workers(processes)
        finally:
            signal.signal(signal.SIGTERM, previous)


def _merge_group(args, shards, group: Path, output: Path) -> None:
    target = output / group
    target.mkdir(parents=True, exist_ok=True)
    if args.apollo_dog_view:
        (target / "dog_view").mkdir()
    liftoff = getattr(args, "apollo_liftoff_s", None) is not None
    if liftoff:
        (target / "launch_view").mkdir()
    metadata = None
    samples = []
    for gpu, start, stop, directory in shards:
        source = directory / group
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        batch = manifest.pop("samples")
        if len(batch) != stop - start:
            raise ValueError(f"GPU {gpu}: expected {stop - start} samples in {source}")
        if metadata is None:
            metadata = manifest
        elif metadata != manifest:
            keys = sorted(
                k
                for k in metadata.keys() | manifest.keys()
                if metadata.get(k) != manifest.get(k)
            )
            raise ValueError(f"GPU {gpu}: scene metadata differs in {source}: {keys}")
        for index, sample in enumerate(batch, start):
            stem = f"frame_{index:06d}"
            names = {"image": f"{stem}.png", "pose": f"{stem}.pose.json"}
            if args.export_skeleton:
                names["skeleton"] = f"{stem}.skeleton.png"
            if args.apollo_dog_view:
                names["dog_view_image"] = f"dog_view/{stem}.png"
                names["dog_view_pose"] = f"dog_view/{stem}.pose.json"
            if liftoff:
                names["launch_view_image"] = f"launch_view/{stem}.png"
                names["launch_view_pose"] = f"launch_view/{stem}.pose.json"
            if sample["time_s"] != index / args.fps:
                raise ValueError(f"GPU {gpu}: wrong timestamp for {stem}")
            for key, name in names.items():
                path = source / name
                if (
                    sample.get(key) != name
                    or not path.is_file()
                    or not path.stat().st_size
                ):
                    raise ValueError(f"GPU {gpu}: invalid {key} for {stem} in {source}")
            if args.apollo_dog_view:
                fixed, dog = (
                    json.loads((source / names[key]).read_text(encoding="utf-8"))
                    for key in ("pose", "dog_view_pose")
                )
                if (
                    fixed["image"] != names["image"]
                    or dog["image"] != names["image"]
                    or fixed["robots"][0]["T_world_root"]
                    != dog["robots"][0]["T_world_root"]
                ):
                    raise ValueError(f"GPU {gpu}: camera labels disagree for {stem}")
                if liftoff:
                    launch = json.loads(
                        (source / names["launch_view_pose"]).read_text(encoding="utf-8")
                    )
                    for view in (fixed, dog, launch):
                        state = view["apollo_ascent"]
                        state.pop("T_camera_ascent")
                        if (
                            state != sample["apollo_ascent"]
                            or state["time_s"] != sample["time_s"]
                            or view["image"] != names["image"]
                            or view["robots"][0]["T_world_root"]
                            != fixed["robots"][0]["T_world_root"]
                        ):
                            raise ValueError(
                                f"GPU {gpu}: launch labels disagree for {stem}"
                            )
            for name in names.values():
                (source / name).rename(target / name)
        samples.extend(batch)

    metadata["samples"] = samples
    if args.apollo_dog_view:
        from srb.cli.commands.agent_snapshot_video import encode_paired_videos

        metadata["videos"] = encode_paired_videos(target, args.fps, samples)
    (target / "manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def collect_parallel(args: argparse.Namespace, argv: list[str], output: Path) -> None:
    """Combine GPU workers in the existing collector's private staging directory."""
    workers = len(args.parallel_gpus)
    boundaries = _frame_boundaries(args.dynamic_frames, workers, args.warmup)
    with TemporaryDirectory(dir=output.parent, prefix=".gpu-workers-") as temporary:
        shards = [
            (
                gpu,
                boundaries[index],
                boundaries[index + 1],
                Path(temporary) / f"gpu_{gpu}",
            )
            for index, gpu in enumerate(args.parallel_gpus)
        ]
        patch_manifest = (
            Path(temporary) / "patches.yaml"
            if args.reference_surface and args.calibration
            else None
        )
        options = _worker_options(
            argv, patch_manifest=patch_manifest, patch_inputs=args.patch_inputs
        )
        _run_workers(shards, options)
        for index in range(args.groups):
            group = Path(".") if args.groups == 1 else Path(f"group_{index:03d}")
            _merge_group(args, shards, group, output)
        surface = shards[0][3] / "surface_detail"
        if surface.is_dir():
            surface.rename(output / "surface_detail")
