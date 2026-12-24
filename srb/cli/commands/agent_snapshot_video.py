"""Encode synchronized fixed, panoramic, bird's-eye, dog-mounted and launch views."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def encode_paired_videos(
    output: Path, fps: int, samples: Sequence[Mapping[str, object]]
) -> dict:
    """Write H.264 videos in manifest order and return their manifest entry."""
    from PIL import Image

    if fps < 1 or not samples:
        raise ValueError(
            "Paired videos require a positive frame rate and at least one sample."
        )
    views = {"fixed_view": "image"}
    for view in ("panorama", "bev", "dog_view", "launch_view"):
        key = f"{view}_image"
        if key in samples[0]:
            views[view] = key
    filenames = {view: f"{view}.mp4" for view in views}
    for filename in filenames.values():
        if os.path.lexists(output / filename):
            raise FileExistsError(output / filename)

    with TemporaryDirectory(dir=output, prefix=".video-") as tmp:
        work = Path(tmp)
        for view, key in views.items():
            # A numbered sequence preserves manifest order, including repeated
            # frames, without relying on a glob or the source file numbering.
            size = None
            for index, sample in enumerate(samples):
                source = output / str(sample[key])
                with Image.open(source) as frame:
                    if size is not None and frame.size != size:
                        raise ValueError(f"Frame size changed at {source}.")
                    size = frame.size
                (work / f"{view}-{index:09d}.png").symlink_to(source.resolve())

            assert size is not None  # The sequence has at least one sample.
            width, height = size
            pix_fmt = "yuv444p" if width % 2 or height % 2 else "yuv420p"
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-xerror",
                    "-filter_threads",
                    "1",
                    "-framerate",
                    str(fps),
                    "-start_number",
                    "0",
                    "-i",
                    str(work / f"{view}-%09d.png"),
                    "-frames:v",
                    str(len(samples)),
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "18",
                    "-preset",
                    "fast",
                    "-pix_fmt",
                    pix_fmt,
                    "-movflags",
                    "+faststart",
                    str(work / filenames[view]),
                ],
                check=False,
                stderr=subprocess.PIPE,
                text=True,
            )
            if result.returncode:
                raise RuntimeError(f"Could not encode {view}: {result.stderr.strip()}")

        published = []
        try:
            for filename in filenames.values():
                # Atomic create: another writer cannot be overwritten between
                # the initial existence check and installation of the videos.
                os.link(work / filename, output / filename)
                published.append(output / filename)
        except BaseException:
            for path in published:
                path.unlink()
            raise
    return {**filenames, "fps": fps, "frame_count": len(samples)}
