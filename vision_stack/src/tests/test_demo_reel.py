"""demo_reel: the playlist checks, the layout, playback speed, and a reel built from synthetic frames."""
import json

import cv2
import pytest

from src.analysis import demo_reel as dr
from src.tests.scenes import SCENES


def _frames(tmp_path, names=("sign_and_lights", "two_boundary"), each=5):
    folder = tmp_path / "frames"
    folder.mkdir()
    i = 0
    for name in names:
        for _ in range(each):
            cv2.imwrite(str(folder / f"{i:06d}.jpg"), SCENES[name])
            i += 1
    return folder


def _playlist(tmp_path, segments, **top):
    path = tmp_path / "playlist.json"
    path.write_text(json.dumps({"fps": 20, "card_s": 0.5, **top, "segments": segments}))
    return path


@pytest.mark.parametrize("a_shape, b_shape", [((270, 480), (383, 864)), ((270, 480), (767, 1728)),
                                              ((270, 480), (800, 400)), ((1000, 300), (300, 1000))])
def test_layout_fits_the_box_without_overlap(a_shape, b_shape):
    w, h = 1256, 566
    (ax, ay, aw, ah), (bx, by, bw, bh) = dr._layout(a_shape, b_shape, w, h)
    for x, y, pw, ph in ((ax, ay, aw, ah), (bx, by, bw, bh)):
        assert x >= 0 and y >= dr.LABEL_H and x + pw <= w and y + ph <= h and pw > 0 and ph > 0
    assert ax + aw <= bx or ay + ah <= by - dr.LABEL_H          # side by side, or stacked with room for b's label


def test_layout_keeps_each_aspect():
    (_, _, aw, ah), (_, _, bw, bh) = dr._layout((270, 480), (767, 1728), 1256, 566)
    assert aw / ah == pytest.approx(480 / 270, rel=0.02)
    assert bw / bh == pytest.approx(1728 / 767, rel=0.02)


@pytest.mark.parametrize("speed, first, total", [(1.0, [1, 1, 1, 1], 4), (0.5, [2, 2, 2, 2], 8), (2.0, [0, 1, 0, 1], 2)])
def test_playback_speed_repeats_or_skips_frames(speed, first, total):
    reps = dr._repeats(speed)
    got = [next(reps) for _ in range(4)]
    assert got == first and sum(got) == total


def test_playlist_sources_resolve_against_its_folder(tmp_path):
    _frames(tmp_path)
    pl = dr.load_playlist(_playlist(tmp_path, [{"source": "frames", "view": "traffic"}]))
    assert pl["segments"][0]["source"] == str(tmp_path / "frames")


@pytest.mark.parametrize("segment, words", [
    ({"view": "traffic"}, "needs a 'source'"),
    ({"source": "frames", "view": "radar"}, "is not one of"),
    ({"source": "missing", "view": "raw"}, "not found"),
    ({"source": "frames", "start": 5, "end": 5}, "0 <= start < end"),
    ({"source": "frames", "speed": 0}, "speed must be above 0"),
])
def test_a_wrong_segment_is_named(tmp_path, segment, words):
    _frames(tmp_path)
    with pytest.raises(dr.PlaylistError, match=words):
        dr.load_playlist(_playlist(tmp_path, [{"card": "fine"}, segment]))


def test_a_playlist_without_segments_is_refused(tmp_path):
    with pytest.raises(dr.PlaylistError, match="non-empty 'segments'"):
        dr.load_playlist(_playlist(tmp_path, []))


def test_the_example_playlist_uses_only_known_views():
    views = {s["view"] for s in dr.EXAMPLE["segments"] if "view" in s}
    assert views <= set(dr.VIEW_NAMES)
    assert {"lanegeo", "stopline", "stop", "traffic", "obstacle", "raw"} <= views


def test_a_reel_from_recorded_frames(tmp_path):
    _frames(tmp_path)
    out = tmp_path / "reel.mp4"
    pl = dr.load_playlist(_playlist(tmp_path, [
        {"card": "Five detections", "sub": "every frame"},
        {"source": "frames", "view": "traffic", "start": 0, "end": 5, "title": "Traffic light", "caption": "lit lamp"},
        {"source": "frames", "view": "lanegeo", "start": 5, "end": 10, "speed": 0.5, "title": "Lane lines"},
        {"source": "frames", "view": "raw", "title": "Raw"},
    ], title="Reel"))
    summary = dr.build(pl, out)
    # Two cards of 0.5 s at 20 FPS, 5 frames, 5 frames at half speed, all 10 raw
    assert [s["frames"] for s in summary["segments"]] == [10, 10, 5, 10, 10]
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == summary["frames"] == 45
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (dr.WIDTH, dr.HEIGHT)
    cap.release()


def test_a_reel_from_a_video(tmp_path):
    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 20, (480, 270))
    for _ in range(6):
        writer.write(SCENES["two_boundary"])
    writer.release()
    summary = dr.build(dr.load_playlist(_playlist(tmp_path, [{"source": "clip.avi", "view": "lane", "end": 4}])),
                       tmp_path / "reel.mp4")
    assert summary["segments"] == [{"title": str(clip), "view": "lane", "frames": 4}]


def test_cli_writes_the_example_once(tmp_path, capsys):
    path = tmp_path / "demo.json"
    assert dr.main([str(path), "--example"]) == 0
    assert json.loads(path.read_text())["segments"] == dr.EXAMPLE["segments"]
    assert dr.main([str(path), "--example"]) == 2
    assert "not overwritten" in capsys.readouterr().err


def test_cli_reports_a_wrong_playlist(tmp_path, capsys):
    path = _playlist(tmp_path, [{"source": "nowhere", "view": "raw"}])
    assert dr.main([str(path), "--out", str(tmp_path / "r.mp4")]) == 2
    assert "not found" in capsys.readouterr().err


def test_frames_picked_by_recorded_frame_id(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    for fid in (100, 101, 103, 104, 107):                      # a recording with gaps
        cv2.imwrite(str(folder / f"{fid:06d}.jpg"), SCENES["two_boundary"])
    pl = dr.load_playlist(_playlist(tmp_path, [{"source": "frames", "first_id": 101, "last_id": 104}]))
    assert dr.build(pl, tmp_path / "reel.mp4")["frames"] == 3     # 101, 103, 104


@pytest.mark.parametrize("segment, words", [
    ({"source": "frames", "start": 0, "first_id": 3}, "not both"),
    ({"source": "frames", "first_id": 9, "last_id": 3}, "before first_id"),
])
def test_frame_id_ranges_are_checked(tmp_path, segment, words):
    _frames(tmp_path)
    with pytest.raises(dr.PlaylistError, match=words):
        dr.load_playlist(_playlist(tmp_path, [segment]))


def test_captions_are_drawn_in_plain_ascii():
    assert dr.plain("Senior Design Day · 20 FPS ≥ 95% at 8–16 cm, ±10°") == \
        "Senior Design Day - 20 FPS >= 95% at 8-16 cm, +/-10 deg"
    assert dr.plain("café ✓").isascii()
