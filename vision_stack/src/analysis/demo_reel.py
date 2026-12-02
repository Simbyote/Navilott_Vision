"""Demo reel: recorded runs as one captioned video, for showing the robot to people who weren't there.

Purpose:
    A demo day needs the robot's view on a screen, but drawing it live costs the
    steering frames (navigation_linker renders after the run for that reason).
    This builds the view afterwards, on any machine: a playlist names clips from
    recorded runs (a run's frames/ folder, or a video such as a rendered nav.avi),
    the detector view for each, and a caption, and the clips go into one MP4 to
    loop beside the course. Each clip shows the camera frame and the view side by
    side under a caption bar, so a passer-by sees what the robot saw and what it
    decided. Title cards go between clips. A clip's frames are picked by position
    (start, end: 0-based, end excluded) or, for a recorded run's frames/ folder,
    by the frame ids nav.csv and p3.csv log (first_id, last_id: both included).

Main package:
    build(playlist, out) -> summary; load_playlist(path); EXAMPLE, the starter playlist.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from src.capture.camera import CaptureError
from src.config import MEASURED
from src.debugger import debug_lane
from src.debugger.live_view import VIEWS, DirectoryFrameSource, VideoFrameSource
from src.params import FPS

RAW = "raw"                              # the source as it is: a rendered nav.avi, a phone video
VIEW_NAMES = (RAW, "lane", *VIEWS)
WIDTH, HEIGHT = 1280, 720
BAR_H = 130                              # caption bar
GAP = 12                                 # between and around the panels
LABEL_H = 30                             # the strip above each panel for its label
BG, BAR, INK, MUTE, ACCENT = (32, 32, 32), (0, 0, 102), (255, 255, 255), (200, 200, 200), (102, 0, 0)
FONT = cv2.FONT_HERSHEY_DUPLEX

EXAMPLE = {
    "title": "Navilott: how the robot sees",
    "subtitle": "Senior Design Day · Vision Pipeline · Mike Orduna",
    "fps": FPS,
    "card_s": 3.0,
    "segments": [
        {"card": "Five detections, every frame", "sub": "20 frames a second, 50 ms from camera to decision"},
        {"source": "runs/nav_RUN/frames", "view": "lanegeo", "start": 0, "end": 200,
         "title": "Lane lines", "caption": "White tape edges, gated by size, shape and brightness; the robot steers to the middle"},
        {"source": "runs/nav_RUN/frames", "view": "stopline", "start": 0, "end": 120,
         "title": "Stop line", "caption": "Seen from about 20 cm; the wheels count down the last 10 cm"},
        {"source": "runs/nav_RUN/frames", "view": "stop", "start": 0, "end": 120,
         "title": "Stop sign", "caption": "Red pixels, then an octagon: 8 corners, solid, with white letters"},
        {"source": "runs/nav_RUN/frames", "view": "traffic", "start": 0, "end": 120,
         "title": "Traffic light", "caption": "A lit lamp is a white-hot center with a colored ring"},
        {"source": "runs/nav_RUN/frames", "view": "obstacle", "start": 0, "end": 120,
         "title": "Obstacles", "caption": "Anything brighter or more colorful than the floor, and big enough to be solid"},
        {"source": "runs/nav_RUN/nav.avi", "view": "raw", "start": 0, "end": 400,
         "title": "Driving the course", "caption": "Every rule's decision, frame by frame"},
        {"card": "What it gets wrong", "sub": "and why: the next steps"},
        {"source": "runs/nav_RUN/frames", "view": "stop", "start": 0, "end": 60,
         "title": "A false stop sign", "caption": "A red traffic lamp passes the red test for a few frames"},
        {"source": "runs/detect_RUN/frames", "view": "traffic", "start": 0, "end": 60,
         "title": "Facing a window", "caption": "Daylight washes out the yellow lamp, so it isn't seen"},
        {"source": "runs/obstacle_RUN/frames", "view": "obstacle", "start": 0, "end": 60,
         "title": "A dark obstacle", "caption": "No brighter or more colorful than the floor, so it can't be found this way"},
    ],
}


class PlaylistError(ValueError):
    """The message says which segment is wrong and how."""


def load_playlist(path) -> dict:
    """The playlist with each source resolved against the playlist's folder; PlaylistError if a segment is wrong."""
    path = Path(path)
    try:
        pl = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PlaylistError(f"can't read playlist {path}: {exc}") from exc
    segs = pl.get("segments")
    if not isinstance(segs, list) or not segs:
        raise PlaylistError("the playlist needs a non-empty 'segments' list")
    for i, s in enumerate(segs, 1):
        if "card" in s:
            continue
        if "source" not in s:
            raise PlaylistError(f"segment {i}: needs a 'source' (or a 'card')")
        view = s.get("view", RAW)
        if view not in VIEW_NAMES:
            raise PlaylistError(f"segment {i}: view {view!r} is not one of {', '.join(VIEW_NAMES)}")
        src = Path(s["source"])
        s["source"] = str(src if src.is_absolute() else path.parent / src)
        if not os.path.exists(s["source"]):
            raise PlaylistError(f"segment {i}: source {s['source']} not found")
        start, end = int(s.get("start", 0)), s.get("end")
        if start < 0 or (end is not None and int(end) <= start):
            raise PlaylistError(f"segment {i}: start {start} and end {end} must give 0 <= start < end")
        ids = s.get("first_id"), s.get("last_id")
        if (ids[0] is not None or ids[1] is not None) and ("start" in s or "end" in s):
            raise PlaylistError(f"segment {i}: pick frames by start/end (position) or first_id/last_id (frame id), not both")
        if None not in ids and int(ids[1]) < int(ids[0]):
            raise PlaylistError(f"segment {i}: last_id {ids[1]} is before first_id {ids[0]}")
        if float(s.get("speed", 1.0)) <= 0:
            raise PlaylistError(f"segment {i}: speed must be above 0")
    return pl


def _source(path: str, fps: float):
    return DirectoryFrameSource(path, fps) if os.path.isdir(path) else VideoFrameSource(path, fps)


def _view(name: str):
    if name == "lane":
        return debug_lane.LaneView(MEASURED.lane_offset)
    v = VIEWS[name](conf_threshold=None)
    if getattr(v, "lane_config", False) is None:
        v.lane_config = MEASURED.lane_offset
    return v


def _render(view, frame, fid: int, ts: int) -> np.ndarray:
    from src.phase2_linker import run_chain       # here, not at import: the linker imports live_view
    chain = run_chain(frame, fid, ts, MEASURED, trace=True)
    data = view.extract(chain, frame)
    view.observe(data)
    return view.render(data, 2)


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """img scaled to fit w x h, centered on the background."""
    out = np.full((h, w, 3), BG, np.uint8)
    ih, iw = img.shape[:2]
    k = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * k)), max(1, int(ih * k))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = small
    return out


def _wrap(text: str, scale: float, thick: int, width: int) -> list[str]:
    lines, cur = [], ""
    for word in plain(text).split():
        trial = f"{cur} {word}".strip()
        if cur and cv2.getTextSize(trial, FONT, scale, thick)[0][0] > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


# OpenCV's Hershey fonts draw ASCII only; anything else would show as "??"
_PLAIN = str.maketrans({"·": "-", "—": "-", "–": "-", "−": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
                        "°": " deg", "≥": ">=", "≤": "<=", "×": "x", "±": "+/-", "…": "...", "→": "->", "²": "2"})


def plain(text: str) -> str:
    """text in the ASCII the caption font can draw: common symbols spelled out, anything else dropped."""
    return text.translate(_PLAIN).encode("ascii", "ignore").decode()


def _text(img, text, x, y, scale, color, thick):
    cv2.putText(img, plain(text), (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def card(title: str, sub: str = "", w: int = WIDTH, h: int = HEIGHT) -> np.ndarray:
    """A title card: the title centered, the subtitle below it."""
    img = np.full((h, w, 3), BAR, np.uint8)
    y = h // 2 - 20
    for line in _wrap(title, 1.6, 3, w - 160):
        tw = cv2.getTextSize(line, FONT, 1.6, 3)[0][0]
        _text(img, line, (w - tw) // 2, y, 1.6, INK, 3)
        y += 60
    for line in _wrap(sub, 0.9, 2, w - 200):
        tw = cv2.getTextSize(line, FONT, 0.9, 2)[0][0]
        _text(img, line, (w - tw) // 2, y + 10, 0.9, MUTE, 2)
        y += 40
    return img


def compose(frame: np.ndarray, panel: np.ndarray | None, title: str, caption: str,
            w: int = WIDTH, h: int = HEIGHT) -> np.ndarray:
    """The caption bar over the camera frame and its view side by side (or the frame alone, for raw)."""
    img = np.full((h, w, 3), BG, np.uint8)
    img[:BAR_H] = BAR
    _text(img, title, GAP + 8, 52, 1.35, INK, 3)
    for i, line in enumerate(_wrap(caption, 0.8, 2, w - 2 * GAP - 16)[:2]):
        _text(img, line, GAP + 8, 92 + i * 30, 0.8, MUTE, 2)
    top, body_w, body_h = BAR_H + GAP, w - 2 * GAP, h - BAR_H - 2 * GAP
    if panel is None:
        img[top:top + body_h, GAP:GAP + body_w] = _fit(frame, body_w, body_h)
        return img
    for (x, y, pw, ph), pic, label in zip(_layout(frame.shape, panel.shape, body_w, body_h),
                                          (frame, panel), ("what the camera sees", "what the robot finds")):
        img[top + y:top + y + ph, GAP + x:GAP + x + pw] = cv2.resize(pic, (pw, ph), interpolation=cv2.INTER_AREA)
        _text(img, label, GAP + x + 2, top + y - 9, 0.65, INK, 2)
    return img


def _layout(a_shape, b_shape, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """
    (x, y, width, height) for two pictures in a w x h box, side by side at one height or stacked at
    one width, whichever shows them larger; each keeps its aspect, and the pair is centered. Each
    picture has LABEL_H free above it for its label.
    """
    ra, rb = a_shape[1] / a_shape[0], b_shape[1] / b_shape[0]          # width over height
    side_h = min(h - LABEL_H, (w - GAP) / (ra + rb))                    # side by side: one height
    stack_w = min(w, (h - 2 * LABEL_H - GAP) / (1 / ra + 1 / rb))       # stacked: one width
    if side_h * side_h * (ra + rb) >= stack_w * stack_w * (1 / ra + 1 / rb):
        ph = int(side_h)
        wa, wb = int(ph * ra), int(ph * rb)
        x0, y0 = (w - wa - GAP - wb) // 2, (h - LABEL_H - ph) // 2 + LABEL_H
        return [(x0, y0, wa, ph), (x0 + wa + GAP, y0, wb, ph)]
    pw = int(stack_w)
    ha, hb = int(pw / ra), int(pw / rb)
    x0 = (w - pw) // 2
    y0 = (h - 2 * LABEL_H - GAP - ha - hb) // 2 + LABEL_H
    return [(x0, y0, pw, ha), (x0, y0 + ha + GAP + LABEL_H, pw, hb)]


def _repeats(speed: float):
    """How many times to write each source frame for a playback speed: 0.5 -> 2 each, 2 -> every other."""
    owed = 0.0
    while True:
        owed += 1.0 / speed
        n = int(owed)
        owed -= n
        yield n


def build(playlist: dict, out, w: int = WIDTH, h: int = HEIGHT) -> dict:
    """Write the reel to out (.mp4); returns each segment's title and frames written, and the totals."""
    fps = float(playlist.get("fps", FPS))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise CaptureError(f"can't write {out}")
    done = []
    try:
        if playlist.get("title"):
            c = card(playlist["title"], playlist.get("subtitle", ""), w, h)
            n = int(round(float(playlist.get("card_s", 3.0)) * fps))
            for _ in range(n):
                writer.write(c)
            done.append({"title": playlist["title"], "frames": n})
        for seg in playlist["segments"]:
            if "card" in seg:
                c = card(seg["card"], seg.get("sub", ""), w, h)
                n = int(round(float(seg.get("seconds", playlist.get("card_s", 3.0))) * fps))
                for _ in range(n):
                    writer.write(c)
                done.append({"title": seg["card"], "frames": n})
                continue
            view_name = seg.get("view", RAW)
            view = None if view_name == RAW else _view(view_name)
            start, end = int(seg.get("start", 0)), seg.get("end")
            first_id, last_id = seg.get("first_id"), seg.get("last_id")
            src = _source(seg["source"], fps)
            reps = _repeats(float(seg.get("speed", 1.0)))
            written = index = 0
            try:
                while end is None or index < int(end):
                    got = src.read()
                    if got is None:
                        break
                    frame, fid, ts = got
                    if frame is None:
                        continue
                    index += 1
                    if index <= start or (first_id is not None and fid < int(first_id)):
                        continue
                    if last_id is not None and fid > int(last_id):
                        break
                    panel = None if view is None else _render(view, frame, fid, ts)
                    shot = compose(frame, panel, seg.get("title", ""), seg.get("caption", ""), w, h)
                    for _ in range(next(reps)):
                        writer.write(shot)
                        written += 1
            finally:
                src.close()
            done.append({"title": seg.get("title", seg["source"]), "view": view_name, "frames": written})
    finally:
        writer.release()
    total = sum(d["frames"] for d in done)
    return {"segments": done, "frames": total, "seconds": round(total / fps, 1), "out": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("playlist", help="the playlist (JSON); with --example, where to write the starter one")
    ap.add_argument("--out", default="demo_reel.mp4", help="the reel to write (default demo_reel.mp4)")
    ap.add_argument("--example", action="store_true", help="write a starter playlist to edit, then stop")
    a = ap.parse_args(argv)
    if a.example:
        if os.path.exists(a.playlist):
            print(f"{a.playlist} exists; not overwritten", file=sys.stderr)
            return 2
        Path(a.playlist).write_text(json.dumps(EXAMPLE, indent=2) + "\n")
        print(f"wrote {a.playlist}: point each 'source' at a run, pick the frames, then build the reel")
        return 0
    try:
        summary = build(load_playlist(a.playlist), a.out)
    except (PlaylistError, CaptureError) as exc:
        print(exc, file=sys.stderr)
        return 2
    for d in summary["segments"]:
        print(f"  {d['frames']:5d} frames  {d.get('view', 'card'):9s} {d['title']}")
    print(f"wrote {summary['out']}: {summary['frames']} frames, {summary['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
