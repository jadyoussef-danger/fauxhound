"""Fast tests. Models are replaced with fakes, so nothing is downloaded."""
import json

import av
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from fauxhound import cli, image, metadata, text, video


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(image, "score_images", lambda images, crop_count=3: [0.1] * len(images))
    monkeypatch.setattr(video, "score_images", lambda images, crop_count=3: [0.9] * len(images))
    monkeypatch.setattr(text, "score_text", lambda value: 0.99)


def save_png(path, **chunks):
    info = PngImagePlugin.PngInfo()
    for key, value in chunks.items():
        info.add_text(key, value)
    Image.new("RGB", (64, 64)).save(path, pnginfo=info)
    return path


def save_video(path, frames=20):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv420p"
        for i in range(frames):
            pixels = np.full((64, 64, 3), i * 10, dtype=np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        out.mux(stream.encode())
    return path


@pytest.mark.parametrize(
    "score, kind, label",
    [
        (0.8, "image", "Likely AI-generated"),
        (0.8, "video", "Likely AI-generated"),
        (0.97, "text", "Likely AI-generated"),
        (0.96, "text", "Uncertain"),
        (0.5, "image", "Uncertain"),
        (0.2, "text", "No strong signs of AI"),
    ],
)
def test_verdict_bands(score, kind, label):
    assert cli.verdict(score, kind) == label


@pytest.mark.parametrize("size", [(4000, 3000), (300, 900), (576, 576), (540, 560), (1, 1), (577, 5000)])
def test_crops_are_full_size_and_inside_image(size):
    white = Image.new("RGB", size, "white")
    for count in (1, 3):
        result = image.crops(white, count)
        assert [c.size for c in result] == [(528, 528)] * count
        # Cropping outside an image pads with black.
        assert all(c.getextrema() == ((255, 255),) * 3 for c in result)


def test_clean_image_has_no_evidence(tmp_path):
    assert metadata.scan_image(save_png(tmp_path / "a.png", Software="GIMP 2.10")) == []


@pytest.mark.parametrize(
    "chunks, expected",
    [
        ({"parameters": "a cat\nSteps: 20, Sampler: Euler"}, "Stable Diffusion"),
        ({"prompt": '{"3": {"class_type": "KSampler"}}'}, "ComfyUI"),
        ({"Software": "NovelAI"}, "NovelAI"),
        ({"XML:com.adobe.xmp": "digitalsourcetype/trainedAlgorithmicMedia"}, "labelled as AI-generated"),
        ({"XML:com.adobe.xmp": "compositeWithTrainedAlgorithmicMedia"}, "partly"),
    ],
)
def test_metadata_evidence(tmp_path, chunks, expected):
    found = metadata.scan_image(save_png(tmp_path / "a.png", **chunks))
    assert len(found) == 1 and expected in found[0]


def test_frames_are_spread_over_video(tmp_path):
    times = [t for t, _ in video.sample_frames(str(save_video(tmp_path / "a.mp4")), 4)]
    assert times == pytest.approx([0.3, 0.8, 1.3, 1.8], abs=0.11)


def test_single_frame_video(tmp_path):
    assert len(video.sample_frames(str(save_video(tmp_path / "a.mp4", frames=1)), 8)) == 1


def test_metadata_overrides_low_score(tmp_path, fake_models, capsys):
    path = save_png(tmp_path / "a.png", Software="Midjourney")
    assert cli.main([str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)[0]
    assert result["verdict"] == "AI label found in file" and result["score"] == 0.1


def test_bad_files_do_not_stop_the_rest(tmp_path, fake_models, capsys):
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    (tmp_path / "empty.png").write_bytes(b"")
    (tmp_path / "notes.xyz").write_text("x")
    (tmp_path / "ok.txt").write_text("hello", encoding="utf-8")
    names = ["broken.jpg", "broken.mp4", "empty.png", "notes.xyz", "missing.png", "ok.txt"]
    assert cli.main([str(tmp_path / n) for n in names] + ["--json"]) == 1
    results = json.loads(capsys.readouterr().out)
    assert ["error" in r for r in results] == [True] * 5 + [False]
    assert "Only 1 words" in results[-1]["notes"][0]


def test_video_and_text_output(tmp_path, fake_models, capsys):
    path = save_video(tmp_path / "a.mp4")
    assert cli.main([str(path), "--text", "hi", "--frames", "3"]) == 0
    out = capsys.readouterr().out
    assert out.count("Likely AI-generated") == 2 and "Frames:" in out
