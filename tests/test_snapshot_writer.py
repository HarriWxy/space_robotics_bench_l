from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from srb.cli.commands.agent_snapshot_render import SnapshotWriter, save_snapshot_view


def test_writer_freezes_reused_annotator_buffer(tmp_path, monkeypatch):
    pixels = np.full((6, 8, 4), (10, 20, 30, 255), dtype=np.uint8)
    annotators = (SimpleNamespace(get_data=lambda: pixels), None)
    release = Event()
    original_save = Image.Image.save

    def delayed_save(image, *args, **kwargs):
        assert release.wait(timeout=5)
        return original_save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", delayed_save)
    with SnapshotWriter(2) as writer:
        try:
            for index, red in enumerate((10, 80)):
                pixels[..., 0] = red
                save_snapshot_view(
                    None,
                    tmp_path / f"{index}.png",
                    annotators,
                    export_pose=False,
                    writer=writer,
                )
            pixels.fill(0)
        finally:
            release.set()

    for index, red in enumerate((10, 80)):
        with Image.open(tmp_path / f"{index}.png") as saved:
            expected = np.full((6, 8, 3), (red, 20, 30), dtype=np.uint8)
            np.testing.assert_array_equal(np.asarray(saved), expected)


def test_background_save_error_reaches_caller_on_exit(tmp_path):
    pixels = np.zeros((6, 8, 3), dtype=np.uint8)
    annotators = (SimpleNamespace(get_data=lambda: pixels), None)
    occupied = tmp_path / "file"
    occupied.touch()
    submitted = False

    with pytest.raises(FileExistsError), SnapshotWriter(1) as writer:
        save_snapshot_view(
            None,
            occupied / "frame.png",
            annotators,
            export_pose=False,
            writer=writer,
        )
        submitted = True
    assert submitted
