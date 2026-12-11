#!/usr/bin/env python3
"""
TLabtool Shorts Pro Builder (v15.0 — Native 9:16 Visual Re-Composer + Script Lock)
==================================================================================
Builds high-retention, visually clean 9:16 (1080x1920) YouTube Shorts from any
TLabtool episode folder across Seasons 1–3:

Major upgrades in v15.0:
  1. 3-Mode Native 9:16 Visual Re-Composition (per shot):
     - SPLIT_CARD (16:9 museum portrait/book card: art on left, bio text on right):
       Extracts ONLY the left artwork/portrait panel (discarding chopped right-side
       bio text), frames it large & centered with subtle Ken Burns zoom over a dark
       blurred atmospheric canvas + thin gold border.
     - WIDE_GRAPHIC (16:9 math/physics diagrams, Venturi pipes, equations, maps):
       Displays the ENTIRE 16:9 graphic intact at full 1080px width centered over
       a blurred motion background so equations & diagrams are NEVER cropped off,
       leaving clean space above for the Hook and below for Kinetic Captions.
     - LIVE_FULL (real B-roll: rivers, candles, skies, live footage):
       Strips cinema letterbox bars (54px) and renders 100% full-bleed 1080x1920
       with face/saliency smart framing + subtle horizontal drift.
  2. Anti-Static B-Roll Cutaway Injection:
     - When a single static card lasts > 8s and episode `assets/scenes/` contains
       clean live B-roll clips, inserts a punchy 3.2s full-bleed B-roll cutaway
       mid-shot to keep Shorts visual rhythm dynamic.
  3. Manifest Script-Locked Captions (Zero Misspelled Scientist Names):
     - Aligns Whisper word timestamps against the official `manifest.json` /
       `episode.json` script (`text_vi` / `text_en`) via fuzzy sequence matching,
       fixing errors like "Hobbitan" -> "L'Hôpital", "138" -> "1738", etc.
  4. Zero-Desync Fast Pacing (22–34s @ 1.08x + A/V-synced jump-cuts), clean
     backslash-free Hook pop banner, ASS vector progress bar (FFmpeg 4.4–7.x
     compatible), single-pass -16 LUFS audio mastering, and 4-frame QC Sheet.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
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
# Episode Discovery, Manifest Loading, Plan & Glossary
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


def load_manifest(ep_dir: Path) -> dict[str, Any]:
    for mp in (ep_dir / "episode.json", ep_dir / "manifest.json", ep_dir / "code" / "manifest.json"):
        if mp.is_file():
            try:
                return json.loads(mp.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
    return {}


def parse_chapters_file(ep_dir: Path, lang: str) -> list[tuple[float, str]]:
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


def load_whisper_prompt(ep_dir: Path, lang: str, chapters: list[tuple[float, str]], manifest: dict[str, Any]) -> str:
    terms: list[str] = []
    for gp in (ep_dir / "glossary.txt", ep_dir / "code" / "glossary.txt"):
        if gp.is_file():
            txt = gp.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                terms.append(txt[:280])
                break
    for key in ("title", f"title_{lang}", "episode_title", "topic"):
        val = manifest.get(key)
        if isinstance(val, str) and val.strip():
            terms.append(val.strip())
    if chapters:
        terms.append(", ".join(title for _, title in chapters[:10]))
    terms.append(re.sub(r"[_-]+", " ", ep_dir.name))
    return " | ".join(t for t in terms if t)[:420]


def load_shorts_plan(ep_dir: Path, lang: str, default_dur_s: float) -> list[dict[str, Any]]:
    for p in (
        ep_dir / "shorts_plan.json",
        ep_dir / "code" / "shorts_plan.json",
        ep_dir / "output" / "shorts_plan.json",
    ):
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
                    "scene_id": str(item.get("scene_id") or "").strip(),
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
    target_dur = round(min(max(min_dur_s + 4.0, max_dur_s - 2.0), max_dur_s), 2)
    plan = load_shorts_plan(ep_dir, lang, target_dur)
    if plan:
        return plan[:count]

    total_dur = ffprobe_duration(video_path)
    usable_end = max(40.0, total_dur - 30.0)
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
            start_s = min(usable_end - min_dur_s, t + 1.2)
            end_s = min(usable_end, start_s + target_dur)
            picked.append(
                {
                    "index": i + 1,
                    "scene_id": "",
                    "start_s": round(start_s, 2),
                    "end_s": round(end_s, 2),
                    "hook": clean_hook_text(title),
                    "title": f"{title} #Shorts",
                    "from_plan": False,
                }
            )
        return picked

    anchors = [0.08, 0.36, 0.64, 0.22, 0.50]
    for i in range(count):
        frac = anchors[i % len(anchors)]
        start_s = max(2.5, min(usable_end - target_dur, total_dur * frac))
        end_s = min(usable_end, start_s + target_dur)
        picked.append(
            {
                "index": i + 1,
                "scene_id": "",
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "hook": "",
                "title": f"{ep_dir.name.replace('_', ' ')} — Part {i + 1} #Shorts",
                "from_plan": False,
            }
        )
    return picked


def find_live_broll_pool(ep_dir: Path) -> list[Path]:
    """Find clean live-action B-roll MP4s in episode assets/scenes/ for anti-static cutaways."""
    pool: list[Path] = []
    skip_tokens = ("outro", "title_reveal", "anim_", "map_", "portrait", "real", "bernoulli", "lhopital", "newton", "hydrodynamica", "academy", "basel", "venice", "neva")
    for sub in (ep_dir / "assets" / "scenes", ep_dir / "code" / "assets" / "scenes"):
        if not sub.is_dir():
            continue
        for p in sorted(sub.iterdir()):
            if not (p.is_file() and p.suffix.lower() == ".mp4" and p.stat().st_size > 1_500_000):
                continue
            low = p.name.lower()
            if any(tok in low for tok in skip_tokens):
                continue
            # Pexels-style live B-roll clips typically have numeric IDs or 'broll_' prefix
            if low.startswith("broll_") or re.match(r"^\d{5,}", low):
                pool.append(p)
    return pool


# ---------------------------------------------------------------------------
# Manifest Script-Locked Caption Alignment (Fixes Proper Nouns & Math Terms)
# ---------------------------------------------------------------------------

def _norm_token(tok: str) -> str:
    s = unicodedata.normalize("NFKD", tok.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def get_reference_script_text(manifest: dict[str, Any], lang: str, scene_id: str = "") -> str:
    scenes = manifest.get("scenes") or []
    key = f"text_{lang}"
    if scene_id:
        for sc in scenes:
            if isinstance(sc, dict) and sc.get("id") == scene_id and sc.get(key):
                return str(sc[key])
    # Fallback: concatenate all scenes' text for global window matching
    return " ".join(str(sc.get(key) or "") for sc in scenes if isinstance(sc, dict) and sc.get(key))


def align_words_to_script(
    whisper_words: list[dict[str, Any]],
    script_text: str,
) -> list[dict[str, Any]]:
    """
    Correct Whisper misspellings (e.g. 'Hobbitan' -> 'L'Hôpital', '138' -> '1738')
    by locating the matching span inside the approved manifest script and mapping
    Whisper's accurate word timestamps onto the official script tokens.
    """
    if not whisper_words or not script_text.strip():
        return whisper_words

    # Split official script into clean display tokens (keep punctuation attached)
    raw_ref = [t for t in re.split(r"\s+", script_text.strip()) if t and t not in ("—", "-", "–")]
    if len(raw_ref) < 5:
        return whisper_words

    w_norm = [_norm_token(w["word"]) for w in whisper_words]
    r_norm = [_norm_token(t) for t in raw_ref]

    # Step 1: Locate best matching contiguous slice inside raw_ref
    win_len = len(w_norm)
    best_score = 0.0
    best_slice = (0, len(r_norm))

    if len(r_norm) > int(win_len * 1.4):
        step = max(1, win_len // 6)
        cand_len = min(len(r_norm), int(win_len * 1.25) + 6)
        for start in range(0, max(1, len(r_norm) - win_len // 2), step):
            end = min(len(r_norm), start + cand_len)
            sm = difflib.SequenceMatcher(None, w_norm, r_norm[start:end], autojunk=False)
            ratio = sm.quick_ratio()
            if ratio > best_score:
                real_ratio = sm.ratio()
                if real_ratio > best_score:
                    best_score = real_ratio
                    best_slice = (start, end)
    else:
        sm = difflib.SequenceMatcher(None, w_norm, r_norm, autojunk=False)
        best_score = sm.ratio()
        best_slice = (0, len(r_norm))

    if best_score < 0.38:
        return whisper_words

    s0, s1 = best_slice
    ref_tokens = raw_ref[s0:s1]
    ref_norm = r_norm[s0:s1]

    # Step 2: Opcode alignment between Whisper words and the matched script window
    sm = difflib.SequenceMatcher(None, w_norm, ref_norm, autojunk=False)
    aligned: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = whisper_words[i1 + k]
                aligned.append({"word": ref_tokens[j1 + k], "start": w["start"], "end": w["end"]})
        elif tag == "replace":
            w_span_start = whisper_words[i1]["start"]
            w_span_end = whisper_words[i2 - 1]["end"]
            n_w = i2 - i1
            # Trim leading/trailing unmatched paragraph tails to the exact n_w spoken span
            sub_j1, sub_j2 = j1, j2
            if i2 == len(w_norm) and (sub_j2 - sub_j1) > n_w:
                sub_j2 = sub_j1 + n_w
            elif i1 == 0 and (sub_j2 - sub_j1) > n_w:
                sub_j1 = sub_j2 - n_w
            n_ref = sub_j2 - sub_j1
            if n_ref > 0 and n_ref <= max(4, int(n_w * 2.2)):
                dt = max(0.08, (w_span_end - w_span_start) / float(n_ref))
                for k in range(n_ref):
                    aligned.append(
                        {
                            "word": ref_tokens[sub_j1 + k],
                            "start": w_span_start + k * dt,
                            "end": w_span_start + (k + 1) * dt,
                        }
                    )
            else:
                aligned.extend(whisper_words[i1:i2])
        elif tag == "delete":
            # Whisper hallucinated extra word or spoke outside ref slice
            if i1 == 0 or i2 == len(w_norm):
                aligned.extend(whisper_words[i1:i2])
        elif tag == "insert":
            # Reference has a short word Whisper skipped inside the middle of the sentence
            if 0 < i1 < len(w_norm) and (j2 - j1) <= 2:
                prev_end = aligned[-1]["end"] if aligned else whisper_words[i1]["start"]
                next_start = whisper_words[i1]["start"]
                span = max(0.12, next_start - prev_end)
                dt = span / float(j2 - j1)
                for k in range(j2 - j1):
                    aligned.append(
                        {
                            "word": ref_tokens[j1 + k],
                            "start": prev_end + k * dt,
                            "end": prev_end + (k + 1) * dt,
                        }
                    )

    return aligned if aligned else whisper_words


# ---------------------------------------------------------------------------
# Letterbox Detection, Scene Cuts & 3-Mode Visual Classifier
# ---------------------------------------------------------------------------

def detect_letterbox_bar_px(clip_path: Path, override_bar_px: int | None = None) -> int:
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
    top_bars, bot_bars = [], []
    for fidx in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, _ = frame.shape[:2]
        max_scan = int(h * 0.16)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(np.percentile(gray, 95)) < 25.0:
            continue
        row_p90 = np.percentile(gray, 90, axis=1)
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
    if bar < 16:
        return 0
    bar = min(bar + 2, 160)
    return bar + (bar % 2)


def detect_shot_boundaries(clip_path: Path, min_shot_s: float = 1.25) -> list[tuple[float, float]]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [(0.0, max(1.0, ffprobe_duration(clip_path)))]

    fps = float(cap.get(cv2.CAP_PROP_FPS) or OUT_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total_frames / fps if (fps > 0 and total_frames > 0) else ffprobe_duration(clip_path)
    if total_frames <= 10 or dur <= min_shot_s * 1.5:
        cap.release()
        return [(0.0, max(0.5, dur))]

    step = max(1, int(round(fps / 6.0)))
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


def classify_and_analyze_shots(
    clip_path: Path,
    shots: list[tuple[float, float]],
    bar_px: int,
) -> list[dict[str, Any]]:
    """
    Classify each shot into one of 3 Native 9:16 Re-Composition modes:
      - SPLIT_CARD: 16:9 dark museum card (artwork on left half, bio text on right half)
                    -> extract clean left artwork box & zoom full vertical!
      - WIDE_GRAPHIC: 16:9 math/physics diagram, equation, or wide map
                    -> keep full 16:9 width intact over atmospheric blurred bg!
      - LIVE_FULL: real B-roll / cinema footage
                    -> full-bleed 9:16 smart-crop!
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [{"t0": t0, "t1": t1, "mode": "LIVE_FULL", "cx": 0.5} for t0, t1 in shots]

    fps = float(cap.get(cv2.CAP_PROP_FPS) or OUT_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None

    analyzed: list[dict[str, Any]] = []
    for t0, t1 in shots:
        f_start = max(0, int(round(t0 * fps)))
        f_end = min(max(0, total_frames - 1), int(round(t1 * fps)))
        mid_idxs = np.linspace(f_start, max(f_start, f_end), num=min(5, max(2, int(t1 - t0))), dtype=int)

        frames = []
        for fidx in mid_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, fr = cap.read()
            if ok and fr is not None:
                h, w = fr.shape[:2]
                if bar_px > 0 and h > 2 * bar_px + 40:
                    fr = fr[bar_px : h - bar_px, :]
                frames.append(fr)

        if not frames:
            analyzed.append({"t0": t0, "t1": t1, "mode": "LIVE_FULL", "cx": 0.5})
            continue

        rep = frames[len(frames) // 2]
        h, w = rep.shape[:2]
        gray = cv2.cvtColor(rep, cv2.COLOR_BGR2GRAY)

        # Metrics for visual classification
        dark_ratio = float(np.mean(gray < 28))
        # Split-card check: dark museum canvas + artwork on left (x<45%) + text-on-dark on right (x>50%)
        left_gray = gray[int(h * 0.10) : int(h * 0.90), int(w * 0.03) : int(w * 0.46)]
        right_gray = gray[int(h * 0.10) : int(h * 0.90), int(w * 0.48) : int(w * 0.96)]
        left_dark = float(np.mean(left_gray < 28))
        right_dark = float(np.mean(right_gray < 28))

        # Horizontal edge/text distribution across left, mid, right thirds
        edges = cv2.Canny(cv2.resize(gray, (320, 180)), 60, 160)
        e_left = float(np.mean(edges[:, :105] > 0))
        e_mid = float(np.mean(edges[:, 105:215] > 0))
        e_right = float(np.mean(edges[:, 215:] > 0))

        # Detect bright border/text on right half typical of museum cards
        right_bright_sparse = float(np.mean(right_gray > 120))
        # Detect motion between first and last sampled frame of this shot
        motion_mad = 0.0
        if len(frames) >= 2:
            g0 = cv2.cvtColor(cv2.resize(frames[0], (160, 90)), cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(cv2.resize(frames[-1], (160, 90)), cv2.COLOR_BGR2GRAY)
            motion_mad = float(np.mean(cv2.absdiff(g0, g1)))

        # Classification logic
        mode = "LIVE_FULL"
        art_box = None

        if dark_ratio > 0.52:
            # Dark background: either a Split-Screen Museum Card, a Dark Math Diagram, or dark live B-roll (candle)
            if right_dark > 0.72 and right_bright_sparse > 0.015 and left_dark < right_dark - 0.08:
                # Left has denser image/portrait, right is dark canvas with bright text lines -> SPLIT_CARD!
                mode = "SPLIT_CARD"
                # Locate tight bounding box of the left artwork panel
                col_bright = np.mean(gray[:, : int(w * 0.49)] > 24, axis=0)
                row_bright = np.mean(gray[:, : int(w * 0.49)] > 24, axis=1)
                xs = np.where(col_bright > 0.08)[0]
                ys = np.where(row_bright > 0.08)[0]
                if len(xs) > 40 and len(ys) > 40:
                    ax0 = max(0, int(xs[0]) - 8)
                    ax1 = min(int(w * 0.48), int(xs[-1]) + 8)
                    ay0 = max(0, int(ys[0]) - 8)
                    ay1 = min(h, int(ys[-1]) + 8)
                    if (ax1 - ax0) >= 240 and (ay1 - ay0) >= 240:
                        art_box = (ax0, ay0, ax1 - ax0, ay1 - ay0)
                if art_box is None:
                    art_box = (int(w * 0.04), int(h * 0.08), int(w * 0.42), int(h * 0.84))
            elif (e_left > 0.012 and e_right > 0.012) or (dark_ratio > 0.65 and e_mid > 0.025 and motion_mad < 14.0):
                # Wide math/physics animation (Venturi pipes, equations across full width)
                mode = "WIDE_GRAPHIC"
            else:
                # Dark live-action footage like candle flame in the dark
                mode = "LIVE_FULL"
        else:
            # Bright/rich frame: check if it's a low-motion parchment antique map or diagram
            hsv = cv2.cvtColor(cv2.resize(rep, (160, 90)), cv2.COLOR_BGR2HSV)
            sat_std = float(np.std(hsv[:, :, 1]))
            if motion_mad < 4.5 and e_left > 0.04 and e_right > 0.04 and sat_std < 38.0:
                mode = "WIDE_GRAPHIC"
            else:
                mode = "LIVE_FULL"

        # Compute smart horizontal center for LIVE_FULL shots
        cx_ratio = 0.5
        if mode == "LIVE_FULL":
            centers, weights = [], []
            for fr in frames:
                fg = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                found_face = False
                if face_cascade is not None and not face_cascade.empty():
                    faces = face_cascade.detectMultiScale(fg, scaleFactor=1.15, minNeighbors=5, minSize=(44, 44))
                    if len(faces) > 0:
                        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                        centers.append((fx + fw * 0.5) / float(w))
                        weights.append(3.5)
                        found_face = True
                if not found_face:
                    sm = cv2.resize(fg, (320, 180))
                    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
                    col_e = cv2.magnitude(gx, gy).mean(axis=0)
                    xs_grid = np.linspace(0.0, 1.0, len(col_e))
                    prior = np.exp(-((xs_grid - 0.5) ** 2) / (2 * 0.28 ** 2))
                    sc = col_e * prior
                    if float(sc.sum()) > 1e-6:
                        centers.append(float((xs_grid * sc).sum() / sc.sum()))
                        weights.append(1.0)
            if centers:
                cx_ratio = float(np.average(centers, weights=weights))

        analyzed.append(
            {
                "t0": t0,
                "t1": t1,
                "mode": mode,
                "cx": round(cx_ratio, 4),
                "art_box": art_box,
            }
        )

    cap.release()
    return analyzed


# ---------------------------------------------------------------------------
# Per-Shot Native 9:16 Video Segment Builder (Re-Composition Engine)
# ---------------------------------------------------------------------------

def render_recomposed_video_track(
    working_clip: Path,
    shots_info: list[dict[str, Any]],
    bar_px: int,
    broll_pool: list[Path],
    out_video_only: Path,
    tmp_dir: Path,
) -> dict[str, int]:
    """
    Re-compose every shot natively to 1080x1920 based on its visual class:
      - SPLIT_CARD: Left artwork extracted cleanly, centered large on atmospheric dark bg
                    (with optional 3.2s live B-roll cutaway if shot > 8.5s!).
      - WIDE_GRAPHIC: Full 16:9 width intact centered with thin gold frame on blurred bg.
      - LIVE_FULL: 100% full-bleed 9:16 with smart crop + subtle horizontal drift.
    """
    w_info = ffprobe_info(working_clip)
    src_w, src_h = w_info["width"], w_info["height"]
    active_h = max(240, src_h - 2 * bar_px)
    scaled_w = int(round((src_w * OUT_H) / float(active_h)))
    scaled_w += scaled_w % 2

    mode_counts = {"SPLIT_CARD": 0, "WIDE_GRAPHIC": 0, "LIVE_FULL": 0, "BROLL_CUTAWAY": 0}
    part_files: list[Path] = []
    broll_cursor = 0

    def encode_live_broll_cutaway(broll_path: Path, dur_s: float, dst: Path) -> bool:
        bdur = ffprobe_duration(broll_path)
        if bdur < 1.5:
            return False
        b_start = min(max(0.0, bdur * 0.2), max(0.0, bdur - dur_s - 0.2))
        vf = (
            f"scale=-2:{OUT_H}:flags=lanczos,"
            f"crop={OUT_W}:{OUT_H}:(iw-{OUT_W})/2:0,"
            f"eq=contrast=1.05:saturation=1.06,"
            f"fps={OUT_FPS},format=yuv420p"
        )
        res = run_cmd(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{b_start:.2f}", "-i", str(broll_path),
                "-t", f"{dur_s:.3f}",
                "-an", "-vf", vf,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                str(dst),
            ],
            check=False,
        )
        return res.returncode == 0 and dst.is_file()

    def render_single_shot(s0: float, s1: float, shot: dict[str, Any], idx_tag: str) -> Path:
        dur = max(0.25, s1 - s0)
        mode = shot["mode"]
        dst = tmp_dir / f"shot_{idx_tag}.mp4"
        bar_f = f"crop=iw:{active_h}:0:{bar_px}," if bar_px > 0 else ""

        if mode == "SPLIT_CARD":
            mode_counts["SPLIT_CARD"] += 1
            ax, ay, aw, ah = shot.get("art_box") or (int(src_w * 0.04), int(active_h * 0.08), int(src_w * 0.42), int(active_h * 0.84))
            # Clamp strictly inside active cropped frame
            ax = max(0, min(src_w - 160, ax))
            ay = max(0, min(active_h - 160, ay))
            aw = max(160, min(src_w - ax, aw))
            ah = max(160, min(active_h - ay, ah))
            # Artwork hero box: fit inside 940x920 centered at y=470..1390 (leaves clean Hook & Caption zones!)
            fc = (
                f"[0:v]{bar_f}crop={aw}:{ah}:{ax}:{ay},split=2[art_bg][art_fg];"
                f"[art_bg]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={OUT_W}:{OUT_H},boxblur=28:3,eq=brightness=-0.26:saturation=0.75[bg];"
                f"[art_fg]scale=940:920:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad=iw+8:ih+8:4:4:#C8A850[fg];"
                f"[bg][fg]overlay=(W-w)/2:430+(920-h)/2,fps={OUT_FPS},format=yuv420p[vout]"
            )
            run_cmd(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{s0:.3f}", "-i", str(working_clip),
                    "-t", f"{dur:.3f}", "-an",
                    "-filter_complex", fc, "-map", "[vout]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                    str(dst),
                ]
            )
            return dst

        if mode == "WIDE_GRAPHIC":
            mode_counts["WIDE_GRAPHIC"] += 1
            # Full 1080px width intact (1080x608) centered cleanly at y=540 on dark blurred atmospheric bg
            fc = (
                f"[0:v]{bar_f}split=2[wbg][wfg];"
                f"[wbg]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={OUT_W}:{OUT_H},boxblur=26:3,eq=brightness=-0.25:saturation=0.80[bg];"
                f"[wfg]scale=1064:-2:flags=lanczos,pad=iw+8:ih+8:4:4:#C8A850[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2-90,fps={OUT_FPS},format=yuv420p[vout]"
            )
            run_cmd(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{s0:.3f}", "-i", str(working_clip),
                    "-t", f"{dur:.3f}", "-an",
                    "-filter_complex", fc, "-map", "[vout]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                    str(dst),
                ]
            )
            return dst

        # LIVE_FULL: 100% full-bleed 9:16 with smart crop + subtle horizontal drift
        mode_counts["LIVE_FULL"] += 1
        max_x = max(0, scaled_w - OUT_W)
        base_x = max(0, min(max_x, int(round(shot["cx"] * scaled_w - OUT_W / 2.0))))
        if dur >= 3.2 and max_x > 64:
            x_start = max(0, min(max_x, base_x - 16))
            x_end = max(0, min(max_x, base_x + 16))
            crop_x = f"({x_start}+{x_end - x_start}*clip(t/{dur:.3f},0,1))"
        else:
            crop_x = str(base_x)

        vf = (
            f"{bar_f}scale={scaled_w}:{OUT_H}:flags=lanczos,"
            f"crop={OUT_W}:{OUT_H}:x='{crop_x}':y=0,"
            f"fps={OUT_FPS},format=yuv420p"
        )
        run_cmd(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{s0:.3f}", "-i", str(working_clip),
                "-t", f"{dur:.3f}", "-an",
                "-vf", vf,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                str(dst),
            ]
        )
        return dst

    # Build all shots, injecting punchy live B-roll cutaways inside long static SPLIT_CARD shots (> 8.5s)
    for idx, shot in enumerate(shots_info):
        s0, s1 = shot["t0"], shot["t1"]
        dur = s1 - s0
        if shot["mode"] == "SPLIT_CARD" and dur >= 8.5 and broll_pool:
            # Split into: [Card part 1] -> [3.2s Live B-roll Cutaway] -> [Card part 2]
            cut_dur = min(3.4, dur * 0.28)
            mid_start = s0 + (dur - cut_dur) * 0.52
            mid_end = mid_start + cut_dur

            part_files.append(render_single_shot(s0, mid_start, shot, f"{idx:02d}a"))
            cut_dst = tmp_dir / f"shot_{idx:02d}b_broll.mp4"
            b_clip = broll_pool[broll_cursor % len(broll_pool)]
            broll_cursor += 1
            if encode_live_broll_cutaway(b_clip, cut_dur, cut_dst):
                mode_counts["BROLL_CUTAWAY"] += 1
                part_files.append(cut_dst)
            else:
                part_files.append(render_single_shot(mid_start, mid_end, shot, f"{idx:02d}b_fb"))
            part_files.append(render_single_shot(mid_end, s1, shot, f"{idx:02d}c"))
        else:
            part_files.append(render_single_shot(s0, s1, shot, f"{idx:02d}"))

    if len(part_files) == 1:
        shutil.copy2(part_files[0], out_video_only)
    else:
        concat_txt = tmp_dir / "concat_shots.txt"
        concat_txt.write_text(
            "".join(f"file '{p.resolve().as_posix()}'\n" for p in part_files),
            encoding="utf-8",
        )
        run_cmd(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c", "copy",
                str(out_video_only),
            ]
        )

    return mode_counts


# ---------------------------------------------------------------------------
# Whisper Transcription, Sentence Snapping & Synced A/V Jump-Cutting
# ---------------------------------------------------------------------------

def transcribe_word_timestamps(
    media_path: Path,
    lang: str,
    initial_prompt: str = "",
) -> list[dict[str, Any]]:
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
    if not words:
        end_raw = min(raw_dur, max_dur_s * speed)
        return 0.0, max(min(raw_dur, 10.0), end_raw), []

    clip_start = max(0.0, words[0]["start"] - 0.12)
    min_raw = min_dur_s * speed
    max_raw = max_dur_s * speed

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
    if not words or total_dur <= 2.0:
        return [(0.0, total_dur)], words

    intervals: list[list[float]] = [[0.0, min(total_dur, words[0]["end"] + keep_pause_s / 2.0)]]
    for i in range(1, len(words)):
        prev_end = words[i - 1]["end"]
        cur_start = words[i]["start"]
        cur_end = words[i]["end"]
        gap = cur_start - prev_end
        if gap > max_pause_s:
            intervals[-1][1] = min(total_dur, prev_end + keep_pause_s * 0.55)
            new_start = max(intervals[-1][1], cur_start - keep_pause_s * 0.45)
            intervals.append([new_start, min(total_dur, cur_end + keep_pause_s * 0.55)])
        else:
            intervals[-1][1] = min(total_dur, max(intervals[-1][1], cur_end + keep_pause_s * 0.55))

    intervals[-1][1] = min(total_dur, max(intervals[-1][1], words[-1]["end"] + 0.25))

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
        parts.append(f"{v_in}setpts=PTS/{speed:.4f}[vout];{a_in}atempo={speed:.4f}[aout]")
    else:
        parts.append(f"{v_in}null[vout];{a_in}anull[aout]")

    run_cmd(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(in_clip),
            "-filter_complex", "".join(parts),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            str(out_clip),
        ]
    )
    return out_clip


# ---------------------------------------------------------------------------
# Visual Overlays (Smooth Gradient, Font Picker, Kinetic ASS, Hook SFX)
# ---------------------------------------------------------------------------

def generate_gradient_overlay(png_path: Path) -> None:
    alpha = np.zeros((OUT_H, OUT_W), dtype=np.uint8)
    top_h = 420
    t_top = np.linspace(0.0, 1.0, top_h, dtype=np.float32)
    a_top = (0.54 * (0.5 * (1.0 + np.cos(np.pi * t_top))) ** 1.35 * 255.0).astype(np.uint8)
    alpha[:top_h, :] = a_top[:, None]

    bot_h = 620
    t_bot = np.linspace(0.0, 1.0, bot_h, dtype=np.float32)
    a_bot = (0.60 * (0.5 * (1.0 - np.cos(np.pi * t_bot))) ** 1.25 * 255.0).astype(np.uint8)
    alpha[OUT_H - bot_h :, :] = np.maximum(alpha[OUT_H - bot_h :, :], a_bot[:, None])

    rgba = np.zeros((OUT_H, OUT_W, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    Image.fromarray(rgba, mode="RGBA").save(png_path)


def generate_hook_whoosh_wav(wav_path: Path, dur_s: float = 0.28) -> None:
    sr = 48000
    n = int(sr * dur_s)
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    kernel = np.ones(18, dtype=np.float32) / 18.0
    filtered = np.convolve(noise, kernel, mode="same")
    freq = np.linspace(95.0, 45.0, n, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    thump = 0.45 * np.sin(phase)
    env = np.maximum(0.0, np.sin(np.pi * (t / dur_s))) ** 1.6
    sig = (0.55 * filtered + thump) * env * 0.22
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])

    import wave
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def pick_caption_font(preferred: str = "") -> str:
    candidates = [preferred, "Be Vietnam Pro", "Montserrat", "Noto Sans", "Liberation Sans", "DejaVu Sans"]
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
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,{font_name},62,&H0000D4FF,&H00FFFFFF,&H00080808,&H96000000,-1,0,0,0,100,100,1,0,1,6,3,8,65,65,190,1
Style: Caption,{font_name},62,&H00FFFFFF,&H0000D4FF,&H00080808,&H90000000,-1,0,0,0,100,100,0,0,1,6,3,2,{SAFE_LEFT_MARGIN_PX},{SAFE_RIGHT_MARGIN_PX},{SAFE_BOTTOM_MARGIN_PX},1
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
            # Escape each line BEFORE joining with \N (prevents stray literal backslash!)
            wrapped_hook = escape_ass(" ".join(hw[:mid])) + r"\N" + escape_ass(" ".join(hw[mid:]))
        else:
            wrapped_hook = escape_ass(hook_text.strip())
        pop_tag = r"{\fad(80,200)\fscx86\fscy86\t(0,130,\fscx105\fscy105)\t(130,220,\fscx100\fscy100)}"
        lines.append(
            f"Dialogue: 2,0:00:00.00,0:00:03.20,Hook,,0,0,0,,{pop_tag}{wrapped_hook}\n"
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
# Core Native 9:16 Vertical Short Pipeline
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
    ref_script_text: str,
    broll_pool: list[Path],
    font_name: str,
    enable_progress_bar: bool,
    enable_hook_sfx: bool,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        probe_cut = tmp_dir / "probe_cut.mp4"
        snapped_cut = tmp_dir / "snapped_cut.mp4"
        paced_cut = tmp_dir / "paced_cut.mp4"
        recomposed_v = tmp_dir / "recomposed_v.mp4"
        ass_file = tmp_dir / "captions.ass"
        grad_png = tmp_dir / "gradient_overlay.png"
        sfx_wav = tmp_dir / "hook_whoosh.wav"

        # 1. Extract probe window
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
        probe_dur = ffprobe_duration(probe_cut)

        # 2. Transcribe -> align to official manifest script -> snap cleanly to sentence boundaries
        raw_words = transcribe_word_timestamps(probe_cut, lang, initial_prompt=whisper_prompt)
        if raw_words and ref_script_text:
            raw_words = align_words_to_script(raw_words, ref_script_text)

        if seg.get("from_plan"):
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

        # 3. True A/V-synced jump-cut pause trimming + speed boost
        if trim_silence and snapped_words:
            intervals, jc_words = compute_jump_cut_intervals(snapped_words, snapped_dur)
        else:
            intervals, jc_words = [(0.0, snapped_dur)], snapped_words

        working_clip = apply_synced_pacing(snapped_cut, paced_cut, intervals, speed=speed)
        final_dur = min(max_dur_s + 1.5, ffprobe_duration(working_clip))

        final_words = [
            {"word": w["word"], "start": w["start"] / speed, "end": w["end"] / speed}
            for w in jc_words
            if (w["start"] / speed) < final_dur
        ]

        # 4. Detect letterbox bars, classify shots (SPLIT_CARD / WIDE_GRAPHIC / LIVE_FULL), and re-compose 9:16!
        bar_px = detect_letterbox_bar_px(working_clip, override_bar_px=bar_px_override)
        shots = detect_shot_boundaries(working_clip)
        shots_info = classify_and_analyze_shots(working_clip, shots, bar_px=bar_px)
        mode_counts = render_recomposed_video_track(
            working_clip=working_clip,
            shots_info=shots_info,
            bar_px=bar_px,
            broll_pool=broll_pool,
            out_video_only=recomposed_v,
            tmp_dir=tmp_dir,
        )

        # 5. Smooth gradient PNG + Script-Locked Kinetic ASS captions + vector progress bar
        generate_gradient_overlay(grad_png)
        hook_text = seg.get("hook") or ""
        if not hook_text and final_words:
            hook_text = clean_hook_text(" ".join(w["word"] for w in final_words[:6]))
        build_ass_subtitles(
            final_words,
            hook_text,
            ass_file,
            font_name=font_name,
            total_dur_s=final_dur,
            enable_progress_bar=enable_progress_bar,
        )

        # 6. Final Mux: [0:v] recomposed 9:16 + [1:a] paced audio + [2:v] gradient + optional [3:a] whoosh SFX
        ass_escaped = str(ass_file).replace("\\", "/").replace(":", "\\:")
        v_chain = (
            f"[0:v][2:v]overlay=0:0:shortest=1,"
            f"ass='{ass_escaped}',"
            f"fps={OUT_FPS},format=yuv420p[vfinal]"
        )

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(recomposed_v),
            "-i", str(working_clip),
            "-loop", "1", "-i", str(grad_png),
        ]

        fade_out_st = max(0.5, final_dur - 0.22)
        if enable_hook_sfx:
            generate_hook_whoosh_wav(sfx_wav)
            cmd.extend(["-i", str(sfx_wav)])
            a_chain = (
                f"[1:a]loudnorm=I=-16:TP=-1.5:LRA=11,"
                f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.22[amain];"
                f"[amain][3:a]amix=inputs=2:duration=first:dropout_transition=0,"
                f"alimiter=limit=0.95[afinal]"
            )
        else:
            a_chain = (
                f"[1:a]loudnorm=I=-16:TP=-1.5:LRA=11,"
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
        "shots_tracked": len(shots_info),
        "visual_modes": mode_counts,
        "letterbox_cropped_px": bar_px,
        "script_aligned": bool(ref_script_text),
        "hook": hook_text,
        "title": seg.get("title") or (f"{hook_text.title()} #Shorts" if hook_text else out_mp4.stem),
        "word_count": len(final_words),
    }


# ---------------------------------------------------------------------------
# 4-Frame QC Contact Sheet
# ---------------------------------------------------------------------------

def generate_qc_sheet(short_files: list[Path], meta_list: list[dict[str, Any]], qc_path: Path) -> None:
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
            font = ImageFont.truetype(fp, 14)
            break
    if font is None:
        font = ImageFont.load_default()

    with tempfile.TemporaryDirectory() as tmp:
        for r_idx, vid in enumerate(short_files):
            dur = max(2.0, ffprobe_duration(vid))
            stamps = [min(0.6, dur * 0.08), dur * 0.34, dur * 0.62, max(0.5, dur * 0.90)]
            info = meta_list[r_idx] if r_idx < len(meta_list) else {}
            vm = info.get("visual_modes") or {}
            mode_tag = "/".join(k[:4] for k, v in vm.items() if v > 0) or "LIVE"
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
                lbl = f"{vid.stem[:14]} | {ts:.1f}s" if c_idx > 0 else f"{vid.stem[:13]} | {mode_tag}"
                draw.rectangle([4, 10, tw - 4, 34], fill=(0, 0, 0))
                draw.text((8, 13), lbl, fill=(255, 212, 0), font=font)
                sheet.paste(tile, (pad + c_idx * (tw + pad), pad + r_idx * (th + pad)))

    sheet.save(qc_path, quality=90)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="TLabtool Native 9:16 Shorts Pro Builder (v15.0)")
    parser.add_argument("--episode_dir", required=True, help="Path to Tap_XX_* episode directory")
    parser.add_argument("--langs", default="en,vi", help="Comma-separated languages (default: en,vi)")
    parser.add_argument("--shorts_count", type=int, default=3, help="Number of Shorts per language")
    parser.add_argument("--min_dur_s", type=float, default=22.0, help="Target minimum Short duration (default: 22s)")
    parser.add_argument("--max_dur_s", type=float, default=34.0, help="Target maximum Short duration (default: 34s)")
    parser.add_argument("--speed", type=float, default=1.08, help="Synced A/V speed multiplier (default: 1.08)")
    parser.add_argument("--trim_silence", action="store_true", default=True, help="Enable A/V-synced jump-cutting (default: on)")
    parser.add_argument("--no_trim_silence", dest="trim_silence", action="store_false", help="Disable jump-cut pause trimming")
    parser.add_argument("--bar_px", type=int, default=None, help="Override top/bottom letterbox crop in px")
    parser.add_argument("--font", default="", help="Preferred caption font family")
    parser.add_argument("--no_progress_bar", action="store_true", help="Disable top gold progress bar")
    parser.add_argument("--no_hook_sfx", action="store_true", help="Disable subtle 0.0s hook whoosh SFX")
    args = parser.parse_args()

    ep_dir = Path(args.episode_dir)
    out_dir = ep_dir / "output"
    shorts_dir = out_dir / "shorts_pro"
    shorts_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(ep_dir)
    broll_pool = find_live_broll_pool(ep_dir)
    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]
    font_name = pick_caption_font(args.font)
    print(
        f"[INFO] TLabtool Shorts Pro Builder v15.0 | Font: {font_name} | "
        f"Target: {args.min_dur_s:.0f}-{args.max_dur_s:.0f}s @ {args.speed:.2f}x | "
        f"Manifest: {'YES' if manifest else 'NO'} | B-roll pool: {len(broll_pool)}"
    )

    metadata: list[dict[str, Any]] = []
    created_files: list[Path] = []

    for lang in langs:
        full_vid = find_full_video(out_dir, lang)
        if not full_vid:
            print(f"[WARN] No Full {lang.upper()} MP4 found in {out_dir}; skipping {lang}.")
            continue

        chapters = parse_chapters_file(ep_dir, lang)
        whisper_prompt = load_whisper_prompt(ep_dir, lang, chapters, manifest)
        print(f"[INFO] Re-composing {args.shorts_count} Native 9:16 Shorts ({lang.upper()}) from {full_vid.name}...")
        segments = auto_select_segments(ep_dir, full_vid, lang, args.shorts_count, args.min_dur_s, args.max_dur_s)

        for seg in segments:
            out_name = f"ShortPro_{seg['index']:02d}_{ep_dir.name}_{lang.upper()}.mp4"
            out_mp4 = shorts_dir / out_name
            ref_script = get_reference_script_text(manifest, lang, scene_id=seg.get("scene_id", ""))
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
                ref_script_text=ref_script,
                broll_pool=broll_pool,
                font_name=font_name,
                enable_progress_bar=not args.no_progress_bar,
                enable_hook_sfx=not args.no_hook_sfx,
            )
            metadata.append(info)
            created_files.append(out_mp4)
            print(
                f"  [OK] {out_name} ({info['duration_s']}s @ {info['speed']}x | "
                f"modes={info['visual_modes']} | script_lock={info['script_aligned']} | words={info['word_count']})"
            )

    if not created_files:
        print("ERROR: No Shorts were generated. Check that Full MP4 exists in output/.", file=sys.stderr)
        return 1

    meta_path = shorts_dir / "shorts_pro_metadata.json"
    meta_path.write_text(
        json.dumps({"version": "15.0", "episode": ep_dir.name, "shorts": metadata}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    generate_qc_sheet(created_files, metadata, shorts_dir / "ShortsPro_QC_Sheet.jpg")
    print(f"[DONE] Generated {len(created_files)} Native 9:16 Shorts -> {shorts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
