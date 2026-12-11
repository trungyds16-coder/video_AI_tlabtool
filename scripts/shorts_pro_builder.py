#!/usr/bin/env python3
"""
TLabtool Shorts Pro Builder (v14.1 — High-Retention Native 9:16 Engine)
=======================================================================
Generates fast-paced, true full-screen 9:16 (1080x1920) YouTube Shorts from any
TLabtool episode folder, engineered specifically for high viewer retention:

Key upgrades in v14.1:
  1. True Full-Bleed 9:16 (Auto Letterbox Strip): Automatically detects and
     crops out TLabtool 16:9 cinema black bars (e.g. BAR=54px top/bottom) BEFORE
     scaling to 1920px height, eliminating top/bottom black strips.
  2. Zero-Desync Fast Pacing:
     - Replaces broken audio-only `silenceremove` + `-c:v copy` with true
       A/V-synced jump-cutting (collapsing dead speech gaps > 0.45s on BOTH
       video and audio via Whisper word timestamps).
     - Adds smooth synced speed-up (default 1.08x via `setpts` + `atempo`) so
       documentary narration feels crisp and punchy without pitch distortion.
  3. Short Duration & Sentence-Boundary Snapping (22-34s):
     - Skips dead intro/transition silence so speech hits within ~0.12s.
     - Snaps clip endings cleanly to sentence boundaries (never cuts mid-word).
  4. Per-Shot Smart Reframing + Subtle Motion:
     - Detects scene cuts inside each Short and computes face/saliency `cx`
       PER SHOT (so left-aligned portraits, right-aligned maps, and centered
       equations are each framed accurately), with gentle horizontal drift on
       long static shots.
  5. Smooth Alpha-Gradient Vignette & Kinetic Captions:
     - Replaces hard-edged `drawbox` bands with a seamless top/bottom alpha
       gradient overlay PNG.
     - Phrase-aware 2-3 word kinetic ASS captions with gold active-word pop,
       Vietnamese-safe bold font auto-selection, YouTube Shorts Safe Zone lock,
       domain-glossary Whisper `initial_prompt`, and a subtle top progress bar.
  6. Single-Pass Audio Mastering (-16 LUFS) + Optional Hook Whoosh SFX +
     4-Frame QC Contact Sheet (`ShortsPro_QC_Sheet.jpg`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_W, OUT_H = 1080, 1920
OUT_FPS = 30
# YouTube Shorts Safe Zone: clear bottom ~24% UI and right ~16% action buttons
SAFE_BOTTOM_MARGIN_PX = int(OUT_H * 0.24)   # ~460px from bottom
SAFE_RIGHT_MARGIN_PX = int(OUT_W * 0.16)    # ~173px from right
SAFE_LEFT_MARGIN_PX = int(OUT_W * 0.06)     # ~65px from left


# ---------------------------------------------------------------------------
# Subprocess & FFprobe Helpers
# ---------------------------------------------------------------------------

def run_cmd(cmd: list[str], check: bool = True, timeout: int = 1800) -> subprocess.CompletedProcess:
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )
    if check and res.returncode != 0:
        err_tail = (res.stderr or "").strip()[-1500:]
        print(f"[CMD FAILED rc={res.returncode}] {' '.join(cmd[:8])} ...\n{err_tail}", file=sys.stderr)
        raise subprocess.CalledProcessError(res.returncode, cmd, output=res.stdout, stderr=res.stderr)
    return res


def ffprobe_info(path: Path) -> dict[str, Any]:
    res = run_cmd(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json",
            str(path),
        ],
        check=False,
    )
    info = {"width": 1920, "height": 1080, "duration": 0.0}
    try:
        data = json.loads(res.stdout or "{}")
        fmt = data.get("format") or {}
        if fmt.get("duration") is not None:
            info["duration"] = max(0.0, float(fmt["duration"]))
        streams = data.get("streams") or []
        if streams:
            info["width"] = int(streams[0].get("width") or 1920)
            info["height"] = int(streams[0].get("height") or 1080)
    except Exception:
        pass
    return info


def ffprobe_duration(path: Path) -> float:
    return float(ffprobe_info(path)["duration"])


# ---------------------------------------------------------------------------
# Episode Discovery, Chapters, Plan & Glossary
# ---------------------------------------------------------------------------

def find_full_video(output_dir: Path, lang: str) -> Path | None:
    if not output_dir.is_dir():
        return None
    patterns = [
        rf"(?:^|_)full_{lang}(?:_|\.|$)",
        rf"_{lang}(?:_remastered|_withoutro|_v\d+)?\.mp4$",
    ]
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        hits = [
            p for p in output_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".mp4"
            and p.stat().st_size > 1_000_000
            and not p.name.lower().startswith(("short_", "shortpro_"))
            and "demo" not in p.name.lower()
            and "preview" not in p.name.lower()
            and "draft" not in p.name.lower()
            and rx.search(p.name)
        ]
        if hits:
            return sorted(hits, key=lambda p: p.stat().st_size, reverse=True)[0]
    return None


def parse_chapters_file(ep_dir: Path, lang: str) -> list[tuple[float, str]]:
    """Parse YouTube-style chapter timestamps (MM:SS or HH:MM:SS Title)."""
    candidates = [
        ep_dir / f"chapters_{lang}.txt",
        ep_dir / f"Chapters_{lang.upper()}.txt",
        ep_dir / "output" / f"chapters_{lang}.txt",
        ep_dir / "chapters.txt",
    ]
    ts_rx = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s+(.+?)\s*$")
    for path in candidates:
        if not path.is_file():
            continue
        chapters: list[tuple[float, str]] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = ts_rx.match(line)
            if not m:
                continue
            hh = int(m.group(1) or 0)
            mm = int(m.group(2))
            ss = int(m.group(3))
            title = re.sub(r"^\d+\.\s*", "", m.group(4)).strip()
            chapters.append((hh * 3600 + mm * 60 + ss, title))
        if chapters:
            return chapters
    return []


def load_whisper_prompt(ep_dir: Path, lang: str, chapters: list[tuple[float, str]]) -> str:
    """Build a concise initial_prompt for Whisper so scientific/historical names spell accurately."""
    terms: list[str] = []
    # Optional user glossary file
    for gp in (ep_dir / "glossary.txt", ep_dir / "code" / "glossary.txt"):
        if gp.is_file():
            txt = gp.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                terms.append(txt[:300])
                break
    # Extract titles from manifest.json if present
    for mp in (ep_dir / "manifest.json", ep_dir / "code" / "manifest.json"):
        if mp.is_file():
            try:
                mdata = json.loads(mp.read_text(encoding="utf-8", errors="replace"))
                for key in ("title", f"title_{lang}", "episode_title", "topic"):
                    val = mdata.get(key)
                    if isinstance(val, str) and val.strip():
                        terms.append(val.strip())
            except Exception:
                pass
            break
    # Include chapter titles
    if chapters:
        terms.append(", ".join(title for _, title in chapters[:10]))
    ep_clean = re.sub(r"[_-]+", " ", ep_dir.name)
    terms.append(ep_clean)
    prompt = " | ".join(t for t in terms if t)
    return prompt[:420]


def load_shorts_plan(ep_dir: Path, lang: str, default_dur_s: float) -> list[dict[str, Any]]:
    """Optional user-curated `shorts_plan.json` for exact timestamps & hooks."""
    for p in (ep_dir / "shorts_plan.json", ep_dir / "code" / "shorts_plan.json"):
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        items = data.get(lang) or data.get("shorts") or (data if isinstance(data, list) else [])
        valid = []
        for idx, item in enumerate(items, 1):
            if not isinstance(item, dict) or "start_s" not in item:
                continue
            start_s = float(item["start_s"])
            end_s = float(item.get("end_s", start_s + default_dur_s))
            valid.append(
                {
                    "index": idx,
                    "start_s": start_s,
                    "end_s": end_s,
                    "hook": str(item.get(f"hook_{lang}") or item.get("hook") or "").strip(),
                    "title": str(item.get(f"title_{lang}") or item.get("title") or "").strip(),
                    "from_plan": True,
                }
            )
        if valid:
            return valid
    return []


def clean_hook_text(text: str) -> str:
    text = re.sub(r"^\d+[\.\:\-\s]+", "", text).strip()
    text = re.sub(r"\([^)]*\)", "", text).strip()
    words = text.split()
    if len(words) > 7:
        text = " ".join(words[:7])
    return text.upper()


def auto_select_segments(
    ep_dir: Path,
    video_path: Path,
    lang: str,
    count: int,
    min_dur_s: float,
    max_dur_s: float,
) -> list[dict[str, Any]]:
    """Select N high-impact 22-34s candidate windows avoiding Intro & 24s Outro."""
    target_dur = round(min(max(min_dur_s + 4.0, max_dur_s - 2.0), max_dur_s), 2)
    plan = load_shorts_plan(ep_dir, lang, target_dur)
    if plan:
        return plan[:count]

    total_dur = ffprobe_duration(video_path)
    usable_end = max(40.0, total_dur - 30.0)  # Exclude 24s Universal Outro + buffer

    chapters = parse_chapters_file(ep_dir, lang)
    skip_words = ("silence", "music", "outro", "verdict", "visualize math", "tlabtool", "intro")
    good_chapters = [
        (t, title)
        for t, title in chapters
        if 3.0 <= t <= usable_end - min_dur_s
        and not any(sw in title.lower() for sw in skip_words)
    ]

    picked: list[dict[str, Any]] = []
    if len(good_chapters) >= count:
        step = len(good_chapters) / float(count)
        for i in range(count):
            t, title = good_chapters[min(len(good_chapters) - 1, int(i * step))]
            # Offset +1.2s past chapter marker to skip typical chapter title card / ink_bloom
            start_s = min(usable_end - min_dur_s, t + 1.2)
            end_s = min(usable_end, start_s + target_dur)
            picked.append(
                {
                    "index": i + 1,
                    "start_s": round(start_s, 2),
                    "end_s": round(end_s, 2),
                    "hook": clean_hook_text(title),
                    "title": f"{title} #Shorts",
                    "from_plan": False,
                }
            )
        return picked

    # Fallback: pick evenly spaced narrative peaks
    anchors = [0.08, 0.36, 0.64, 0.22, 0.50]
    for i in range(count):
        frac = anchors[i % len(anchors)]
        start_s = max(2.5, min(usable_end - target_dur, total_dur * frac))
        end_s = min(usable_end, start_s + target_dur)
        picked.append(
            {
                "index": i + 1,
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "hook": "",
                "title": f"{ep_dir.name.replace('_', ' ')} — Part {i + 1} #Shorts",
                "from_plan": False,
            }
        )
    return picked


# ---------------------------------------------------------------------------
# Letterbox Detection, Scene Cuts & Per-Shot Smart Framing
# ---------------------------------------------------------------------------

def detect_letterbox_bar_px(clip_path: Path, override_bar_px: int | None = None) -> int:
    """
    Detect symmetric top/bottom cinema letterbox black bars (e.g. 54px in
    TLabtool v9.1 1920x1080 renders) so the 9:16 output is 100% full-bleed.
    """
    if override_bar_px is not None:
        return max(0, int(override_bar_px))

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.release()
        return 0

    sample_idxs = np.linspace(0, max(0, total_frames - 1), num=min(10, total_frames), dtype=int)
    top_bars: list[int] = []
    bot_bars: list[int] = []

    for fidx in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        max_scan = int(h * 0.16)  # Never crop more than 16% per edge
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        row_p90 = np.percentile(gray, 90, axis=1)

        # Ignore completely black fade frames
        if float(np.percentile(gray, 95)) < 25.0:
            continue

        tb = 0
        while tb < max_scan and row_p90[tb] < 14.0:
            tb += 1
        bb = 0
        while bb < max_scan and row_p90[h - 1 - bb] < 14.0:
            bb += 1
        top_bars.append(tb)
        bot_bars.append(bb)

    cap.release()
    if not top_bars or not bot_bars:
        return 0

    bar = int(min(np.median(top_bars), np.median(bot_bars)))
    # Require >= 16px to treat as intentional letterbox; round up by 2px for clean edge
    if bar < 16:
        return 0
    bar = min(bar + 2, 160)
    # Keep even pixel count for yuv420p
    return bar + (bar % 2)


def detect_shot_boundaries(clip_path: Path, min_shot_s: float = 1.25) -> list[tuple[float, float]]:
    """
    Detect visual scene cuts inside a short clip using HSV histogram correlation
    so each shot gets its own optimal horizontal smart-crop center.
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [(0.0, max(1.0, ffprobe_duration(clip_path)))]

    fps = float(cap.get(cv2.CAP_PROP_FPS) or OUT_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total_frames / fps if (fps > 0 and total_frames > 0) else ffprobe_duration(clip_path)
    if total_frames <= 10 or dur <= min_shot_s * 1.5:
        cap.release()
        return [(0.0, max(0.5, dur))]

    step = max(1, int(round(fps / 6.0)))  # Sample ~6 fps for fast detection
    prev_hist = None
    prev_gray = None
    cuts: list[float] = [0.0]

    for fidx in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        t_sec = fidx / fps
        if prev_hist is not None and prev_gray is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            mad = float(np.mean(cv2.absdiff(prev_gray, gray)))
            if (corr < 0.72 or mad > 24.0) and (t_sec - cuts[-1]) >= min_shot_s and (dur - t_sec) >= 0.8:
                cuts.append(round(t_sec, 3))
        prev_hist = hist
        prev_gray = gray

    cap.release()
    cuts.append(round(dur, 3))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def compute_shot_crop_centers(
    clip_path: Path,
    shots: list[tuple[float, float]],
    bar_px: int,
) -> list[dict[str, float]]:
    """
    Compute optimal horizontal center ratio (0.0..1.0) PER SHOT using face
    detection (priority) + Sobel visual saliency centroid (fallback).
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [{"t0": t0, "t1": t1, "cx": 0.5} for t0, t1 in shots]

    fps = float(cap.get(cv2.CAP_PROP_FPS) or OUT_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None

    results: list[dict[str, float]] = []
    for t0, t1 in shots:
        f_start = max(0, int(round(t0 * fps)))
        f_end = min(max(0, total_frames - 1), int(round(t1 * fps)))
        num_samples = min(6, max(2, int((t1 - t0) * 1.5)))
        samples = np.linspace(f_start, max(f_start, f_end), num=num_samples, dtype=int)

        centers: list[float] = []
        weights: list[float] = []
        for fidx in samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if bar_px > 0 and h > 2 * bar_px + 40:
                frame = frame[bar_px : h - bar_px, :]
                h, w = frame.shape[:2]

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found_face = False
            if face_cascade is not None and not face_cascade.empty():
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.15, minNeighbors=5, minSize=(44, 44)
                )
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    centers.append((fx + fw * 0.5) / float(w))
                    weights.append(3.5)
                    found_face = True

            if not found_face:
                small = cv2.resize(gray, (320, 180))
                gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
                mag = cv2.magnitude(gx, gy)
                col_energy = mag.mean(axis=0)
                xs = np.linspace(0.0, 1.0, len(col_energy))
                center_prior = np.exp(-((xs - 0.5) ** 2) / (2 * 0.28 ** 2))
                score = col_energy * center_prior
                if float(score.sum()) > 1e-6:
                    cx = float((xs * score).sum() / score.sum())
                    centers.append(cx)
                    weights.append(1.0)

        cx_ratio = float(np.average(centers, weights=weights)) if centers else 0.5
        results.append({"t0": t0, "t1": t1, "cx": round(cx_ratio, 4)})

    cap.release()
    return results


def build_dynamic_crop_x_expr(
    shot_centers: list[dict[str, float]],
    scaled_w: int,
    drift_px: int = 32,
) -> str:
    """
    Build an FFmpeg per-shot `crop` x-expression with subtle horizontal Ken Burns
    drift on longer shots (> 3.2s) so vertical framing stays dynamic and alive.
    """
    max_x = max(0, scaled_w - OUT_W)
    if max_x == 0 or not shot_centers:
        return "0"

    def clamp_x(val: float) -> int:
        return max(0, min(max_x, int(round(val))))

    # Default fallback expression (last shot's center)
    expr = str(clamp_x(shot_centers[-1]["cx"] * scaled_w - OUT_W / 2.0))

    # Build nested if(lt(t, t1), shot_expr, ...) from back to front
    for idx in range(len(shot_centers) - 1, -1, -1):
        sc = shot_centers[idx]
        t0, t1 = sc["t0"], sc["t1"]
        dur = max(0.1, t1 - t0)
        base_x = clamp_x(sc["cx"] * scaled_w - OUT_W / 2.0)

        if dur >= 3.2 and max_x > drift_px * 2:
            direction = 1 if (idx % 2 == 0) else -1
            x_start = clamp_x(base_x - direction * (drift_px / 2.0))
            x_end = clamp_x(base_x + direction * (drift_px / 2.0))
            delta = x_end - x_start
            if delta != 0:
                shot_expr = f"({x_start}+{delta}*clip((t-{t0:.3f})/{dur:.3f},0,1))"
            else:
                shot_expr = str(base_x)
        else:
            shot_expr = str(base_x)

        if idx == len(shot_centers) - 1:
            expr = shot_expr
        else:
            expr = f"if(lt(t,{t1:.3f}),{shot_expr},{expr})"

    return expr


# ---------------------------------------------------------------------------
# Whisper Transcription, Sentence Snapping & Synced A/V Jump-Cutting
# ---------------------------------------------------------------------------

def transcribe_word_timestamps(
    media_path: Path,
    lang: str,
    initial_prompt: str = "",
) -> list[dict[str, Any]]:
    """Run faster-whisper (int8 CPU) to get word-level timestamps."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return []

    model_size = "small" if lang == "vi" else "base.en"
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    kwargs: dict[str, Any] = {
        "language": lang,
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 250},
    }
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt

    segments, _ = model.transcribe(str(media_path), **kwargs)
    words: list[dict[str, Any]] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            tok = (w.word or "").strip()
            if tok:
                words.append({"word": tok, "start": float(w.start), "end": float(w.end)})
    return words


def snap_window_to_sentences(
    words: list[dict[str, Any]],
    raw_dur: float,
    min_dur_s: float,
    max_dur_s: float,
    speed: float,
) -> tuple[float, float, list[dict[str, Any]]]:
    """
    Trim dead intro silence so speech hits immediately (~0.12s), and snap the
    outro cleanly to a sentence boundary inside [min_dur_s, max_dur_s] (in
    post-speed output time).
    """
    if not words:
        end_raw = min(raw_dur, max_dur_s * speed)
        return 0.0, max(min(raw_dur, 10.0), end_raw), []

    # Start right before first spoken word (eliminates dead 1-2s chapter lead-in)
    clip_start = max(0.0, words[0]["start"] - 0.12)
    min_raw = min_dur_s * speed
    max_raw = max_dur_s * speed

    # Find candidate sentence endings (punctuation or natural pause >= 0.35s)
    best_end: float | None = None
    fallback_end: float | None = None

    for i, w in enumerate(words):
        rel_end = w["end"] - clip_start
        if rel_end > max_raw:
            break
        if rel_end >= min_raw:
            fallback_end = w["end"] + 0.22
            tok = w["word"].strip()
            next_gap = (words[i + 1]["start"] - w["end"]) if (i + 1 < len(words)) else 9.9
            if tok.endswith((".", "!", "?", "…")) or next_gap >= 0.38:
                best_end = w["end"] + 0.24

    if best_end is not None:
        clip_end = min(raw_dur, best_end)
    elif fallback_end is not None:
        clip_end = min(raw_dur, fallback_end)
    else:
        clip_end = min(raw_dur, clip_start + max_raw)

    # Shift words into [0, clip_end - clip_start]
    snapped_words: list[dict[str, Any]] = []
    for w in words:
        if w["end"] <= clip_start or w["start"] >= clip_end:
            continue
        snapped_words.append(
            {
                "word": w["word"],
                "start": max(0.0, w["start"] - clip_start),
                "end": min(clip_end - clip_start, w["end"] - clip_start),
            }
        )
    return clip_start, clip_end, snapped_words


def compute_jump_cut_intervals(
    words: list[dict[str, Any]],
    total_dur: float,
    max_pause_s: float = 0.45,
    keep_pause_s: float = 0.14,
) -> tuple[list[tuple[float, float]], list[dict[str, Any]]]:
    """
    Collapse long silent pauses (> max_pause_s) down to keep_pause_s and return:
      1. Clean [start, end] keep-intervals for SYNCED video+audio concat.
      2. Remapped word timestamps aligned to the jump-cut timeline.
    """
    if not words or total_dur <= 2.0:
        return [(0.0, total_dur)], words

    # Build raw keep intervals around speech runs
    intervals: list[list[float]] = [[0.0, min(total_dur, words[0]["end"] + keep_pause_s / 2.0)]]
    for i in range(1, len(words)):
        prev_end = words[i - 1]["end"]
        cur_start = words[i]["start"]
        cur_end = words[i]["end"]
        gap = cur_start - prev_end
        if gap > max_pause_s:
            # Close previous interval with small tail, open new interval with small lead
            intervals[-1][1] = min(total_dur, prev_end + keep_pause_s * 0.55)
            new_start = max(intervals[-1][1], cur_start - keep_pause_s * 0.45)
            intervals.append([new_start, min(total_dur, cur_end + keep_pause_s * 0.55)])
        else:
            intervals[-1][1] = min(total_dur, max(intervals[-1][1], cur_end + keep_pause_s * 0.55))

    # Include short natural ending tail
    intervals[-1][1] = min(total_dur, max(intervals[-1][1], words[-1]["end"] + 0.25))

    # Merge any tiny/overlapping intervals
    merged: list[tuple[float, float]] = []
    for s, e in intervals:
        if e - s < 0.08:
            continue
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((round(s, 3), round(e, 3)))

    if not merged:
        return [(0.0, total_dur)], words

    # Remap word timestamps to concatenated timeline
    remapped: list[dict[str, Any]] = []
    cum_offsets: list[tuple[float, float, float]] = []
    acc = 0.0
    for s, e in merged:
        cum_offsets.append((s, e, acc))
        acc += e - s

    for w in words:
        mid = 0.5 * (w["start"] + w["end"])
        for s, e, offset in cum_offsets:
            if s - 0.05 <= mid <= e + 0.05:
                ns = max(offset, offset + (w["start"] - s))
                ne = min(offset + (e - s), offset + (w["end"] - s))
                if ne <= ns:
                    ne = ns + 0.08
                remapped.append({"word": w["word"], "start": ns, "end": ne})
                break

    return merged, remapped


def apply_synced_pacing(
    in_clip: Path,
    out_clip: Path,
    intervals: list[tuple[float, float]],
    speed: float,
) -> Path:
    """
    Apply TRUE A/V-synced jump-cutting + speed boost (`setpts` + `atempo`) so
    video and audio NEVER drift apart.
    """
    speed = max(0.85, min(1.35, float(speed)))
    is_single_full = len(intervals) == 1 and intervals[0][0] <= 0.05 and abs(speed - 1.0) < 0.005
    if is_single_full:
        shutil.copy2(in_clip, out_clip)
        return out_clip

    parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, (s, e) in enumerate(intervals):
        parts.append(
            f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}];"
            f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{idx}];"
        )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    n = len(intervals)
    if n > 1:
        parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vcat][acat];")
        v_in, a_in = "[vcat]", "[acat]"
    else:
        v_in, a_in = "[v0]", "[a0]"

    if abs(speed - 1.0) >= 0.005:
        parts.append(
            f"{v_in}setpts=PTS/{speed:.4f}[vout];"
            f"{a_in}atempo={speed:.4f}[aout]"
        )
    else:
        parts.append(f"{v_in}null[vout];{a_in}anull[aout]")

    fc = "".join(parts)
    run_cmd(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(in_clip),
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            str(out_clip),
        ]
    )
    return out_clip


# ---------------------------------------------------------------------------
# Visual Overlays (Smooth Alpha Gradient, Font Picker, Kinetic ASS, Hook SFX)
# ---------------------------------------------------------------------------

def generate_gradient_overlay(png_path: Path) -> None:
    """Create a 1080x1920 RGBA smooth top/bottom vignette PNG (no hard drawbox seam)."""
    alpha = np.zeros((OUT_H, OUT_W), dtype=np.uint8)

    # Top fade: y = 0..440 (cosine smoothstep from 0.56 -> 0.0)
    top_h = 440
    t_top = np.linspace(0.0, 1.0, top_h, dtype=np.float32)
    a_top = (0.56 * (0.5 * (1.0 + np.cos(np.pi * t_top))) ** 1.35 * 255.0).astype(np.uint8)
    alpha[:top_h, :] = a_top[:, None]

    # Bottom fade: y = 1280..1920 (cosine smoothstep from 0.0 -> 0.62)
    bot_h = 640
    t_bot = np.linspace(0.0, 1.0, bot_h, dtype=np.float32)
    a_bot = (0.62 * (0.5 * (1.0 - np.cos(np.pi * t_bot))) ** 1.25 * 255.0).astype(np.uint8)
    alpha[OUT_H - bot_h :, :] = np.maximum(alpha[OUT_H - bot_h :, :], a_bot[:, None])

    rgba = np.zeros((OUT_H, OUT_W, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    Image.fromarray(rgba, mode="RGBA").save(png_path)


def generate_hook_whoosh_wav(wav_path: Path, dur_s: float = 0.28) -> None:
    """Synthesize a clean, subtle cinematic whoosh/pop at t=0.0s (no external file needed)."""
    sr = 48000
    n = int(sr * dur_s)
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)

    # Smooth moving-average lowpass for warm whoosh texture
    kernel = np.ones(18, dtype=np.float32) / 18.0
    filtered = np.convolve(noise, kernel, mode="same")

    # Add gentle sub-bass thump (95Hz -> 45Hz)
    freq = np.linspace(95.0, 45.0, n, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    thump = 0.45 * np.sin(phase)

    env = np.maximum(0.0, np.sin(np.pi * (t / dur_s))) ** 1.6
    sig = (0.55 * filtered + thump) * env * 0.22  # Subtle -14dB peak
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])

    import wave
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def pick_caption_font(preferred: str = "") -> str:
    """Select the boldest available Vietnamese-safe modern sans font on the system."""
    candidates = [
        preferred,
        "Be Vietnam Pro",
        "Montserrat",
        "Noto Sans",
        "Liberation Sans",
        "DejaVu Sans",
    ]
    installed = ""
    try:
        res = run_cmd(["fc-list", ":", "family"], check=False, timeout=15)
        installed = (res.stdout or "").lower()
    except Exception:
        pass

    for fam in candidates:
        if fam and fam.lower() in installed:
            return fam
    return "DejaVu Sans"


def format_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    hh = int(sec // 3600)
    mm = int((sec % 3600) // 60)
    ss = int(sec % 60)
    cs = int(round((sec - math.floor(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"


def escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def chunk_words_naturally(words: list[dict[str, Any]], max_words: int = 3, max_chars: int = 18) -> list[list[dict[str, Any]]]:
    """Group words into punchy 2-3 word phrase-aware chunks (breaking cleanly on punctuation)."""
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0

    for w in words:
        tok = w["word"].strip()
        if not tok:
            continue
        projected = cur_chars + len(tok) + (1 if cur else 0)
        if cur and (len(cur) >= max_words or projected > max_chars):
            chunks.append(cur)
            cur = []
            cur_chars = 0
        cur.append(w)
        cur_chars += len(tok) + (1 if len(cur) > 1 else 0)
        if tok.endswith((",", ".", "!", "?", ";", ":", "…")):
            chunks.append(cur)
            cur = []
            cur_chars = 0

    if cur:
        chunks.append(cur)
    return chunks


def build_ass_subtitles(
    words: list[dict[str, Any]],
    hook_text: str,
    ass_path: Path,
    font_name: str,
    total_dur_s: float = 0.0,
    enable_progress_bar: bool = True,
) -> None:
    """
    Create high-retention ASS subtitles:
      - Top 3.2s Cinema Hook Banner (pop-in animation, bold gold)
      - Phrase-aware kinetic word-highlight captions with active-word scale pop
        locked strictly inside YouTube Shorts Safe Zone.
    """
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,{font_name},64,&H0000D4FF,&H00FFFFFF,&H00080808,&H96000000,-1,0,0,0,100,100,1,0,1,6,3,8,70,70,220,1
Style: Caption,{font_name},60,&H00FFFFFF,&H0000D4FF,&H00080808,&H90000000,-1,0,0,0,100,100,0,0,1,6,3,2,{SAFE_LEFT_MARGIN_PX},{SAFE_RIGHT_MARGIN_PX},{SAFE_BOTTOM_MARGIN_PX},1
Style: ProgBar,{font_name},10,&H1800D4FF,&H0000D4FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    if enable_progress_bar and total_dur_s > 0.5:
        dur_ms = max(500, int(round(total_dur_s * 1000)))
        lines.append(
            f"Dialogue: 3,0:00:00.00,{format_ass_time(total_dur_s)},ProgBar,,0,0,0,,"
            f"{{\\an7\\pos(0,0)\\bord0\\shad0\\fscx1\\fscy100\\t(0,{dur_ms},\\fscx100)\\p1}}"
            f"m 0 0 l {OUT_W} 0 {OUT_W} 7 0 7{{\\p0}}\n"
        )

    if hook_text:
        hw = hook_text.strip().split()
        if len(hw) > 4:
            mid = math.ceil(len(hw) / 2)
            wrapped_hook = " ".join(hw[:mid]) + "\\N" + " ".join(hw[mid:])
        else:
            wrapped_hook = hook_text.strip()
        pop_tag = r"{\fad(80,200)\fscx86\fscy86\t(0,130,\fscx105\fscy105)\t(130,220,\fscx100\fscy100)}"
        lines.append(
            f"Dialogue: 2,0:00:00.00,0:00:03.20,Hook,,0,0,0,,{pop_tag}{escape_ass(wrapped_hook)}\n"
        )

    chunks = chunk_words_naturally(words, max_words=3, max_chars=18)
    for chunk in chunks:
        for active_idx, active_w in enumerate(chunk):
            t0 = active_w["start"]
            t1 = active_w["end"]
            if active_idx + 1 < len(chunk):
                t1 = max(t1, chunk[active_idx + 1]["start"])
            if t1 <= t0 + 0.04:
                t1 = t0 + 0.12

            parts = []
            for j, wobj in enumerate(chunk):
                wtxt = escape_ass(wobj["word"].upper())
                if j == active_idx:
                    parts.append(
                        f"{{\\c&H0000D4FF&\\fscx108\\fscy108}}{wtxt}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                    )
                else:
                    parts.append(wtxt)
            lines.append(
                f"Dialogue: 1,{format_ass_time(t0)},{format_ass_time(t1)},Caption,,0,0,0,,{' '.join(parts)}\n"
            )

    ass_path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Core 9:16 Vertical Short Render Pipeline
# ---------------------------------------------------------------------------

def render_vertical_short(
    src_video: Path,
    seg: dict[str, Any],
    lang: str,
    out_mp4: Path,
    min_dur_s: float,
    max_dur_s: float,
    speed: float,
    trim_silence: bool,
    bar_px_override: int | None,
    whisper_prompt: str,
    font_name: str,
    enable_progress_bar: bool,
    enable_hook_sfx: bool,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        probe_cut = tmp_dir / "probe_cut.mp4"
        snapped_cut = tmp_dir / "snapped_cut.mp4"
        paced_cut = tmp_dir / "paced_cut.mp4"
        ass_file = tmp_dir / "captions.ass"
        grad_png = tmp_dir / "gradient_overlay.png"
        sfx_wav = tmp_dir / "hook_whoosh.wav"

        # 1. Extract generous probe window so sentence snapping never runs short
        base_span = max(max_dur_s * speed + 12.0, (seg["end_s"] - seg["start_s"]) + 8.0)
        run_cmd(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{seg['start_s']:.2f}",
                "-i", str(src_video),
                "-t", f"{base_span:.2f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                str(probe_cut),
            ]
        )

        probe_info = ffprobe_info(probe_cut)
        probe_dur = probe_info["duration"]

        # 2. Transcribe probe window -> snap to first spoken word & clean sentence end
        raw_words = transcribe_word_timestamps(probe_cut, lang, initial_prompt=whisper_prompt)
        if seg.get("from_plan"):
            # Respect user-curated plan end while still skipping dead intro silence
            plan_span = min(probe_dur, max(10.0, seg["end_s"] - seg["start_s"]))
            clip_start, clip_end, snapped_words = snap_window_to_sentences(
                raw_words, plan_span + 3.0, min(min_dur_s, plan_span * 0.7), min(max_dur_s, plan_span / speed + 2.0), speed
            )
        else:
            clip_start, clip_end, snapped_words = snap_window_to_sentences(
                raw_words, probe_dur, min_dur_s, max_dur_s, speed
            )

        snapped_dur = max(5.0, clip_end - clip_start)
        run_cmd(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{clip_start:.3f}",
                "-i", str(probe_cut),
                "-t", f"{snapped_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                str(snapped_cut),
            ]
        )

        # 3. True A/V-synced jump-cut silence removal + speed boost (ZERO desync)
        if trim_silence and snapped_words:
            intervals, jc_words = compute_jump_cut_intervals(snapped_words, snapped_dur)
        else:
            intervals, jc_words = [(0.0, snapped_dur)], snapped_words

        working_clip = apply_synced_pacing(snapped_cut, paced_cut, intervals, speed=speed)
        final_dur = min(max_dur_s + 1.5, ffprobe_duration(working_clip))

        # Scale word timestamps by `speed` to match `setpts`/`atempo`
        final_words = [
            {
                "word": w["word"],
                "start": w["start"] / speed,
                "end": w["end"] / speed,
            }
            for w in jc_words
            if (w["start"] / speed) < final_dur
        ]

        # 4. Auto-detect letterbox bars & compute PER-SHOT smart framing
        bar_px = detect_letterbox_bar_px(working_clip, override_bar_px=bar_px_override)
        w_info = ffprobe_info(working_clip)
        src_w, src_h = w_info["width"], w_info["height"]
        active_h = max(240, src_h - 2 * bar_px)
        # Width after scaling active_h -> OUT_H (even integer matching FFmpeg scale=-2:OUT_H)
        scaled_w = int(round((src_w * OUT_H) / float(active_h)))
        scaled_w += scaled_w % 2

        shots = detect_shot_boundaries(working_clip)
        shot_centers = compute_shot_crop_centers(working_clip, shots, bar_px=bar_px)
        crop_x_expr = build_dynamic_crop_x_expr(shot_centers, scaled_w=scaled_w, drift_px=30)

        # 5. Build smooth gradient PNG + Kinetic ASS captions
        generate_gradient_overlay(grad_png)
        hook_text = seg.get("hook") or ""
        if not hook_text and final_words:
            hook_text = clean_hook_text(" ".join(w["word"] for w in final_words[:6]))
        build_ass_subtitles(final_words, hook_text, ass_file, font_name=font_name, total_dur_s=final_dur, enable_progress_bar=enable_progress_bar)

        # 6. Final Single-Pass Full-Bleed Render
        ass_escaped = str(ass_file).replace("\\", "/").replace(":", "\\:")
        crop_bar_filter = f"crop=iw:{active_h}:0:{bar_px}," if bar_px > 0 else ""
        # Filter graph: [0:v] letterbox strip -> scale -> dynamic per-shot crop -> gradient overlay -> ASS (incl. progress bar)
        v_chain = (
            f"[0:v]{crop_bar_filter}"
            f"scale={scaled_w}:{OUT_H}:flags=lanczos,"
            f"crop={OUT_W}:{OUT_H}:x='{crop_x_expr}':y=0[vbase];"
            f"[vbase][1:v]overlay=0:0:shortest=1,"
            f"ass='{ass_escaped}',"
            f"fps={OUT_FPS},format=yuv420p[vfinal]"
        )

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(working_clip),
            "-loop", "1", "-i", str(grad_png),
        ]

        fade_out_st = max(0.5, final_dur - 0.22)
        if enable_hook_sfx:
            generate_hook_whoosh_wav(sfx_wav)
            cmd.extend(["-i", str(sfx_wav)])
            a_chain = (
                f"[0:a]loudnorm=I=-16:TP=-1.5:LRA=11,"
                f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.22[amain];"
                f"[amain][2:a]amix=inputs=2:duration=first:dropout_transition=0,"
                f"alimiter=limit=0.95[afinal]"
            )
        else:
            a_chain = (
                f"[0:a]loudnorm=I=-16:TP=-1.5:LRA=11,"
                f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.22,"
                f"alimiter=limit=0.95[afinal]"
            )

        cmd.extend(
            [
                "-t", f"{final_dur:.3f}",
                "-filter_complex", f"{v_chain};{a_chain}",
                "-map", "[vfinal]", "-map", "[afinal]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-movflags", "+faststart",
                str(out_mp4),
            ]
        )
        run_cmd(cmd)

    return {
        "filename": out_mp4.name,
        "lang": lang,
        "source_start_s": round(seg["start_s"] + clip_start, 2),
        "source_end_s": round(seg["start_s"] + clip_end, 2),
        "duration_s": round(ffprobe_duration(out_mp4), 2),
        "speed": speed,
        "jump_cuts": len(intervals),
        "shots_tracked": len(shot_centers),
        "letterbox_cropped_px": bar_px,
        "hook": hook_text,
        "title": seg.get("title") or (f"{hook_text.title()} #Shorts" if hook_text else out_mp4.stem),
        "word_count": len(final_words),
    }


# ---------------------------------------------------------------------------
# 4-Frame QC Contact Sheet
# ---------------------------------------------------------------------------

def generate_qc_sheet(short_files: list[Path], meta_list: list[dict[str, Any]], qc_path: Path) -> None:
    """Create a 4-frame-per-Short QC contact sheet (0.6s Hook, 30%, 65%, 92%)."""
    if not short_files:
        return
    tw, th, pad = 270, 480, 10
    cols = 4
    rows = len(short_files)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (12, 12, 16))
    font = None
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, 15)
            break
    if font is None:
        font = ImageFont.load_default()

    with tempfile.TemporaryDirectory() as tmp:
        for r_idx, vid in enumerate(short_files):
            dur = max(2.0, ffprobe_duration(vid))
            stamps = [min(0.6, dur * 0.08), dur * 0.32, dur * 0.65, max(0.5, dur * 0.92)]
            info = meta_list[r_idx] if r_idx < len(meta_list) else {}
            tag = f"bar:{info.get('letterbox_cropped_px', 0)} shots:{info.get('shots_tracked', 1)}"
            for c_idx, ts in enumerate(stamps):
                tile_p = Path(tmp) / f"t_{r_idx}_{c_idx}.jpg"
                run_cmd(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-ss", f"{ts:.2f}", "-i", str(vid),
                        "-frames:v", "1",
                        "-vf", f"scale={tw}:{th}",
                        "-q:v", "3", str(tile_p),
                    ],
                    check=False,
                )
                tile = Image.open(tile_p).convert("RGB") if tile_p.is_file() else Image.new("RGB", (tw, th), (25, 25, 25))
                draw = ImageDraw.Draw(tile)
                lbl = f"{vid.stem[:16]} | {ts:.1f}s" if c_idx > 0 else f"{vid.stem[:14]} | {tag}"
                draw.rectangle([4, 10, tw - 4, 34], fill=(0, 0, 0))
                draw.text((8, 13), lbl, fill=(255, 212, 0), font=font)
                sheet.paste(tile, (pad + c_idx * (tw + pad), pad + r_idx * (th + pad)))

    sheet.save(qc_path, quality=90)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="TLabtool High-Retention Native 9:16 Shorts Pro Builder (v14.1)")
    parser.add_argument("--episode_dir", required=True, help="Path to Tap_XX_* episode directory")
    parser.add_argument("--langs", default="en,vi", help="Comma-separated languages (default: en,vi)")
    parser.add_argument("--shorts_count", type=int, default=3, help="Number of Shorts per language")
    parser.add_argument("--min_dur_s", type=float, default=22.0, help="Target minimum Short duration (default: 22s)")
    parser.add_argument("--max_dur_s", type=float, default=34.0, help="Target maximum Short duration (default: 34s)")
    parser.add_argument("--speed", type=float, default=1.08, help="Synced A/V speed multiplier (default: 1.08)")
    parser.add_argument("--trim_silence", action="store_true", default=True, help="Enable A/V-synced jump-cutting on long pauses (default: on)")
    parser.add_argument("--no_trim_silence", dest="trim_silence", action="store_false", help="Disable jump-cut pause trimming")
    parser.add_argument("--bar_px", type=int, default=None, help="Override top/bottom letterbox crop in px (default: auto-detect)")
    parser.add_argument("--font", default="", help="Preferred caption font family (auto-detects Vietnamese-safe bold sans)")
    parser.add_argument("--no_progress_bar", action="store_true", help="Disable top gold retention progress bar")
    parser.add_argument("--no_hook_sfx", action="store_true", help="Disable subtle 0.0s hook whoosh SFX")
    args = parser.parse_args()

    ep_dir = Path(args.episode_dir)
    out_dir = ep_dir / "output"
    shorts_dir = out_dir / "shorts_pro"
    shorts_dir.mkdir(parents=True, exist_ok=True)

    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]
    font_name = pick_caption_font(args.font)
    print(f"[INFO] TLabtool Shorts Pro Builder v14.1 | Font: {font_name} | Target: {args.min_dur_s:.0f}-{args.max_dur_s:.0f}s @ {args.speed:.2f}x")

    metadata: list[dict[str, Any]] = []
    created_files: list[Path] = []

    for lang in langs:
        full_vid = find_full_video(out_dir, lang)
        if not full_vid:
            print(f"[WARN] No Full {lang.upper()} MP4 found in {out_dir}; skipping {lang}.")
            continue

        chapters = parse_chapters_file(ep_dir, lang)
        whisper_prompt = load_whisper_prompt(ep_dir, lang, chapters)
        print(f"[INFO] Building {args.shorts_count} High-Retention 9:16 Shorts ({lang.upper()}) from {full_vid.name}...")
        segments = auto_select_segments(ep_dir, full_vid, lang, args.shorts_count, args.min_dur_s, args.max_dur_s)

        for seg in segments:
            out_name = f"ShortPro_{seg['index']:02d}_{ep_dir.name}_{lang.upper()}.mp4"
            out_mp4 = shorts_dir / out_name
            info = render_vertical_short(
                src_video=full_vid,
                seg=seg,
                lang=lang,
                out_mp4=out_mp4,
                min_dur_s=args.min_dur_s,
                max_dur_s=args.max_dur_s,
                speed=args.speed,
                trim_silence=args.trim_silence,
                bar_px_override=args.bar_px,
                whisper_prompt=whisper_prompt,
                font_name=font_name,
                enable_progress_bar=not args.no_progress_bar,
                enable_hook_sfx=not args.no_hook_sfx,
            )
            metadata.append(info)
            created_files.append(out_mp4)
            print(
                f"  [OK] {out_name} ({info['duration_s']}s @ {info['speed']}x | "
                f"bar_crop={info['letterbox_cropped_px']}px | shots={info['shots_tracked']} | "
                f"jump_cuts={info['jump_cuts']} | words={info['word_count']})"
            )

    if not created_files:
        print("ERROR: No Shorts were generated. Check that Full MP4 exists in output/.", file=sys.stderr)
        return 1

    meta_path = shorts_dir / "shorts_pro_metadata.json"
    meta_path.write_text(
        json.dumps({"version": "14.0", "episode": ep_dir.name, "shorts": metadata}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    generate_qc_sheet(created_files, metadata, shorts_dir / "ShortsPro_QC_Sheet.jpg")
    print(f"[DONE] Generated {len(created_files)} Native 9:16 Shorts -> {shorts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
