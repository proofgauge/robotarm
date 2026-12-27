"""Temporary files and a three-sample offline scene exercise local output safety."""

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from robotarm import cli, renderer
from robotarm._output import save_image, save_json


def rejected(args):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def unexpected(*args, **kwargs):
    pytest.fail("Destination checks should precede simulation or rendering")


@pytest.mark.parametrize(
    ("command", "suffix"),
    [
        ("render", ".png"),
        ("trajectory", ".json"),
        ("sheet", ".png"),
        ("demo", ".gif"),
    ],
)
def test_cli_checks_format_and_existing_outputs_first(tmp_path, monkeypatch, command, suffix):
    monkeypatch.setattr(cli, "simulate", unexpected)
    monkeypatch.setattr(renderer, "simulate", unexpected)
    monkeypatch.setattr(renderer, "_background", unexpected)
    existing = tmp_path / ("previous" + suffix)
    existing.write_bytes(b"approved")
    rejected([command, "-o", str(existing)])
    assert existing.read_bytes() == b"approved"

    wrong = tmp_path / ("other.png" if suffix != ".png" else "other.json")
    wrong.write_bytes(b"other")
    rejected([command, "-o", str(wrong), "--force"])
    assert wrong.read_bytes() == b"other"
    rejected([command, "-o", str(tmp_path / "unnamed")])
    assert set(tmp_path.iterdir()) == {existing, wrong}


def test_cli_round_trip_rejects_cross_format_even_with_force(tmp_path):
    options = ["--preset", "figure-eight", "--frames", "3"]
    trace = tmp_path / "sample.JSON"
    png = tmp_path / "frame.PNG"
    assert cli.main(["trajectory", *options, "-o", str(trace)]) == 0
    assert json.loads(trace.read_bytes())["telemetry"]["frames"] == 3
    assert cli.main(["render", *options, "--width", "320", "--height", "180", "-o", str(png)]) == 0
    with Image.open(png) as image:
        assert image.format == "PNG" and image.size == (320, 180)
        image.load()
    before = trace.read_bytes(), png.read_bytes()
    rejected(["render", *options, "-o", str(trace), "--force"])
    rejected(["trajectory", *options, "-o", str(png), "--force"])
    assert (trace.read_bytes(), png.read_bytes()) == before
    assert cli.main(["trajectory", *options, "--speed", "2", "--force", "-o", str(trace)]) == 0
    assert json.loads(trace.read_bytes())["telemetry"]["duration_s"] == 3.0


def test_python_preset_accepts_frame_count_and_protects_existing_image(tmp_path):
    out = tmp_path / "nested" / "pose.png"
    renderer.render_preset("figure-eight", out, frames=3, width=320, height=180)
    with pytest.raises(FileExistsError):
        renderer.render_preset("figure-eight", out, overwrite=False)
    with Image.open(out) as image:
        assert image.size == (320, 180)
        image.verify()


@pytest.mark.parametrize("failure", ["disk", "cancel", "truncated"])
def test_partial_image_write_never_publishes(tmp_path, monkeypatch, failure):
    target = tmp_path / "pose.png"
    target.write_bytes(b"approved")
    monkeypatch.setattr(cli, "simulate", lambda *a, **kw: SimpleNamespace(frames=3))
    monkeypatch.setattr(cli, "render_frame", lambda *a: Image.new("RGB", (32, 18)))

    def save(image, path, *args, **kwargs):
        Path(path).write_bytes(b"truncated")
        assert target.read_bytes() == b"approved"
        if failure == "disk":
            raise OSError("disk full")
        if failure == "cancel":
            raise KeyboardInterrupt

    monkeypatch.setattr(Image.Image, "save", save)
    args = ["render", "--force", "-o", str(target)]
    if failure == "cancel":
        with pytest.raises(KeyboardInterrupt):
            cli.main(args)
    else:
        rejected(args)
    assert target.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [target]


def test_short_json_write_cannot_replace_previous_output(tmp_path, monkeypatch):
    dest = tmp_path / "scene.json"
    dest.write_bytes(b'{"prior": true}')
    original = Path.write_bytes
    monkeypatch.setattr(Path, "write_bytes", lambda p, data: original(p, data[:3]))
    with pytest.raises(OSError, match="Incomplete"):
        save_json('{"replacement": true}', dest, overwrite=True)
    assert json.loads(dest.read_bytes()) == {"prior": True}
    assert list(tmp_path.iterdir()) == [dest]


def test_python_gif_round_trip_and_preservation(tmp_path, monkeypatch):
    monkeypatch.setattr(renderer, "simulate", lambda *a, **kw: None)
    monkeypatch.setattr(
        renderer, "render_frame", lambda scene, k, *a: Image.new("RGB", (16, 16), (80 * k, 1, 2))
    )
    dest = tmp_path / "demo.gif"
    renderer.render_demo_gif(dest, ("figure-eight",), frames_per=3, overwrite=False)
    with Image.open(dest) as image:
        assert image.n_frames == 3
        for i in range(3):
            image.seek(i)
            assert image.info["duration"] == 100
            assert image.convert("RGB").getpixel((0, 0)) == (80 * i, 1, 2)
    with pytest.raises(FileExistsError):
        renderer.render_demo_gif(dest, overwrite=False)


def test_file_appearing_after_preflight_is_preserved(tmp_path, monkeypatch):
    target = tmp_path / "update.json"
    original = os.link

    def publish(source, destination):
        target.write_bytes(b"another writer")
        original(source, destination)

    monkeypatch.setattr(os, "link", publish)
    with pytest.raises(FileExistsError):
        save_json("[]", target, overwrite=False)
    assert target.read_bytes() == b"another writer"


def test_storage_without_hard_links(tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "links unavailable")

    monkeypatch.setattr(os, "link", unsupported)
    target = tmp_path / "preview.png"
    save_image(Image.new("RGB", (32, 18)), target, overwrite=False)
    with Image.open(target) as image:
        image.verify()

    def failed(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(Path, "replace", failed)
    with pytest.raises(OSError, match="publication failed"):
        save_json("[]", tmp_path / "curve.json", overwrite=False)
    assert list(tmp_path.iterdir()) == [target]


def test_directory_and_symlink_rejected_even_with_force(tmp_path):
    directory = tmp_path / "dir.png"
    directory.mkdir()
    rejected(["render", "--force", "-o", str(directory)])
    actual = tmp_path / "actual.json"
    actual.write_bytes(b"original")
    alias = tmp_path / "alias.json"
    try:
        alias.symlink_to(actual)
    except (NotImplementedError, OSError):
        pytest.skip("Links unavailable")
    rejected(["trajectory", "--force", "-o", str(alias)])
    assert alias.is_symlink() and actual.read_bytes() == b"original"
