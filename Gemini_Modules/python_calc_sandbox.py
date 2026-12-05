"""
Gemini_Modules/python_calc_sandbox.py
=====================================
Secret-scrubbed Python / OpenCV / ffprobe / Pillow sandbox for Gemini-directed
mathematical timeline calculations and motion-graphic asset generation.

Design invariants:
  1. NO secrets ever enter the child process environment (.env tokens, API keys,
     GitHub PATs, and Telegram tokens are stripped).
  2. Strict wall-clock timeout (default 20s) prevents runaway/infinite loops.
  3. Execution is confined to an explicit per-clip working directory (`work_dir`).
  4. Fast pre-built C/NumPy helpers (`probe_media`, `detect_scene_cuts_cv`,
     `compute_xfade_offsets`, `probe_audio_beats`, `ensure_even_dims`) are
     directly importable by sandbox scripts so Gemini doesn't waste tokens
     rewriting DSP boilerplate.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("python_calc_sandbox")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Whitelisted safe environment variable names allowed in sandbox subprocesses
_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PYTHONUSERBASE",
    "PYTHONPATH",
    "LANG",
    "LC_ALL",
)


def build_scrubbed_env(work_dir: str, repo_root: Optional[str] = None) -> Dict[str, str]:
    """Builds a minimal child environment with all API keys and tokens stripped."""
    env: Dict[str, str] = {}
    for k in _SAFE_ENV_KEYS:
        val = os.environ.get(k)
        if val is not None:
            env[k] = val
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["AMTCE_WORK_DIR"] = os.path.abspath(work_dir)
    env["AMTCE_REPO_ROOT"] = os.path.abspath(repo_root or _REPO_ROOT)
    # Force MPLCONFIGDIR / XDG caches inside work_dir if libraries look for them
    env["MPLCONFIGDIR"] = os.path.join(work_dir, ".cache")
    return env


def ensure_even_dims(width: int, height: int) -> Tuple[int, int]:
    """Rounds pixel dimensions down to even integers required by libx264 yuv420p."""
    w = max(2, int(width) - (int(width) % 2))
    h = max(2, int(height) - (int(height) % 2))
    return w, h


def compute_xfade_offsets(
    clip_durations: List[float],
    transition_durations: List[float],
) -> List[float]:
    """
    Computes exact FFmpeg `xfade` offset timestamps for a sequence of N clips.

    For N clips and N-1 transitions:
        offset[0] = clip_durations[0] - transition_durations[0]
        offset[k] = offset[k-1] + clip_durations[k] - transition_durations[k]
    """
    if not clip_durations or len(clip_durations) < 2:
        return []
    offsets: List[float] = []
    cumulative = float(clip_durations[0])
    for idx in range(len(clip_durations) - 1):
        t_dur = float(transition_durations[idx]) if idx < len(transition_durations) else 0.35
        offset = max(0.0, round(cumulative - t_dur, 4))
        offsets.append(offset)
        cumulative = offset + float(clip_durations[idx + 1])
    return offsets


def probe_media(path: str) -> Dict[str, Any]:
    """Runs ffprobe on `path` and returns normalized stream/duration geometry."""
    info: Dict[str, Any] = {
        "exists": False,
        "path": os.path.abspath(path) if path else "",
        "width": 0,
        "height": 0,
        "fps": 30.0,
        "duration": 0.0,
        "has_audio": False,
        "video_codec": None,
        "audio_codec": None,
        "pix_fmt": None,
    }
    if not path or not os.path.isfile(path):
        return info

    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0 or not proc.stdout:
            return info
        data = json.loads(proc.stdout)
        fmt = data.get("format") or {}
        streams = data.get("streams") or []

        info["exists"] = True
        info["duration"] = round(float(fmt.get("duration") or 0.0), 4)

        for st in streams:
            ctype = st.get("codec_type")
            if ctype == "video" and not info["video_codec"]:
                info["width"] = int(st.get("width") or 0)
                info["height"] = int(st.get("height") or 0)
                info["video_codec"] = st.get("codec_name")
                info["pix_fmt"] = st.get("pix_fmt")
                raw_rate = st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1"
                try:
                    num_s, den_s = str(raw_rate).split("/")
                    den = float(den_s)
                    if den > 0:
                        fps = float(num_s) / den
                        if 1.0 <= fps <= 240.0:
                            info["fps"] = round(fps, 3)
                except Exception:
                    pass
                if info["duration"] <= 0 and st.get("duration"):
                    info["duration"] = round(float(st["duration"]), 4)
            elif ctype == "audio" and not info["has_audio"]:
                info["has_audio"] = True
                info["audio_codec"] = st.get("codec_name")
                if info["duration"] <= 0 and st.get("duration"):
                    info["duration"] = round(float(st["duration"]), 4)
    except Exception as exc:
        logger.debug("ffprobe notice for %s: %s", path, exc)
    return info


def detect_scene_cuts_cv(
    video_path: str,
    diff_threshold: float = 26.0,
    max_samples: int = 360,
) -> Dict[str, Any]:
    """
    Fast OpenCV scene-cut & motion-energy probe.
    Prefers Core_Modules.scene_intel when available, with a lightweight cv2 frame-diff fallback.
    """
    cuts: List[float] = [0.0]
    energy_samples: List[Dict[str, float]] = []
    duration = 0.0

    if not video_path or not os.path.isfile(video_path):
        return {"cuts_s": cuts, "duration_s": 0.0, "motion_arc": energy_samples}

    try:
        from Core_Modules.scene_intel import SceneIntel
        si = SceneIntel()
        if hasattr(si, "detect_scenes"):
            scene_res = si.detect_scenes(video_path)
            if isinstance(scene_res, dict) and scene_res.get("cuts"):
                cuts = sorted({round(float(c), 3) for c in scene_res["cuts"]})
                duration = float(scene_res.get("duration") or 0.0)
                return {"cuts_s": cuts, "duration_s": duration, "motion_arc": energy_samples, "source": "scene_intel"}
    except Exception:
        pass

    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"cuts_s": cuts, "duration_s": 0.0, "motion_arc": energy_samples}
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = round(total_frames / fps, 3) if fps > 0 and total_frames > 0 else 0.0
        step = max(1, total_frames // max_samples) if total_frames > max_samples else max(1, int(fps // 2))

        prev_gray = None
        frame_idx = 0
        while frame_idx < max(1, total_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            ts = round(frame_idx / fps, 3) if fps > 0 else 0.0
            if prev_gray is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                energy_samples.append({"t": ts, "energy": round(diff, 2)})
                if diff >= diff_threshold and (not cuts or ts - cuts[-1] >= 0.45):
                    cuts.append(ts)
            prev_gray = gray
            frame_idx += step
        cap.release()
    except Exception as exc:
        logger.debug("OpenCV scene probe notice for %s: %s", video_path, exc)

    return {"cuts_s": cuts, "duration_s": duration, "motion_arc": energy_samples[:40], "source": "cv2"}


def probe_audio_beats(audio_or_video_path: str) -> Dict[str, Any]:
    """Extracts BPM and beat timestamps using Audio_Modules.beat_engine."""
    result: Dict[str, Any] = {"bpm": 120.0, "beats_s": [], "drops_s": []}
    if not audio_or_video_path or not os.path.isfile(audio_or_video_path):
        return result
    try:
        from Audio_Modules.beat_engine import BeatEngine
        be = BeatEngine()
        analysis = be.analyze(audio_or_video_path)
        if isinstance(analysis, dict):
            result["bpm"] = round(float(analysis.get("bpm") or 120.0), 2)
            beats = analysis.get("beats") or analysis.get("beat_times") or []
            result["beats_s"] = [round(float(b), 3) for b in beats[:120]]
            drops = analysis.get("drops") or analysis.get("drop_times") or []
            result["drops_s"] = [round(float(d), 3) for d in drops[:20]]
    except Exception as exc:
        logger.debug("BeatEngine probe notice: %s", exc)
    return result


def probe_speech_boundaries(audio_or_video_path: str) -> Dict[str, Any]:
    """Extracts speech/silence boundary windows when available."""
    result: Dict[str, Any] = {"speech_segments": [], "silence_windows": []}
    if not audio_or_video_path or not os.path.isfile(audio_or_video_path):
        return result
    try:
        from Audio_Modules import speech_boundary_detector as sbd
        if hasattr(sbd, "detect_speech_segments"):
            segs = sbd.detect_speech_segments(audio_or_video_path)
            if isinstance(segs, list):
                result["speech_segments"] = segs[:40]
        elif hasattr(sbd, "analyze_speech_boundaries"):
            res = sbd.analyze_speech_boundaries(audio_or_video_path)
            if isinstance(res, dict):
                result.update(res)
    except Exception as exc:
        logger.debug("Speech boundary probe notice: %s", exc)
    return result


class PythonCalcSandbox:
    """
    Isolated Python execution sandbox for short timeline math & motion-asset scripts.
    """

    def __init__(self, timeout_seconds: int = 20, repo_root: Optional[str] = None):
        self.timeout_seconds = max(3, int(timeout_seconds))
        self.repo_root = os.path.abspath(repo_root or _REPO_ROOT)

    def run_script(
        self,
        code: str,
        work_dir: Optional[str] = None,
        context_vars: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Executes `code` inside `work_dir` with scrubbed env vars and returns
        stdout, stderr, exit_code, and created asset paths (.png/.ass/.srt/.json).
        """
        if not code or not str(code).strip():
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "Empty Python script supplied.",
                "created_files": [],
                "elapsed_ms": 0,
            }

        owned_tmp = False
        if work_dir is None:
            work_dir = tempfile.mkdtemp(prefix="gemini_calc_")
            owned_tmp = True
        else:
            os.makedirs(work_dir, exist_ok=True)

        work_dir = os.path.abspath(work_dir)
        os.makedirs(os.path.join(work_dir, ".cache"), exist_ok=True)

        context_json_path = os.path.join(work_dir, "_sandbox_context.json")
        with open(context_json_path, "w", encoding="utf-8") as cf:
            json.dump(context_vars or {}, cf, indent=2, default=str)

        before_files = set(self._scan_files(work_dir))

        script_path = os.path.join(work_dir, "_sandbox_script.py")
        preamble = (
            "import json, os, sys\n"
            f"_REPO_ROOT = {self.repo_root!r}\n"
            f"_WORK_DIR = {work_dir!r}\n"
            "if _REPO_ROOT not in sys.path:\n"
            "    sys.path.insert(0, _REPO_ROOT)\n"
            "with open(os.path.join(_WORK_DIR, '_sandbox_context.json'), 'r', encoding='utf-8') as _f:\n"
            "    SANDBOX_CONTEXT = json.load(_f)\n"
            "from Gemini_Modules.python_calc_sandbox import (\n"
            "    probe_media, detect_scene_cuts_cv, probe_audio_beats,\n"
            "    probe_speech_boundaries, compute_xfade_offsets, ensure_even_dims\n"
            ")\n\n"
        )
        with open(script_path, "w", encoding="utf-8") as sf:
            sf.write(preamble + code)

        env = build_scrubbed_env(work_dir, self.repo_root)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, script_path],
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            after_files = set(self._scan_files(work_dir))
            new_files = sorted(
                f for f in (after_files - before_files)
                if os.path.basename(f) not in ("_sandbox_script.py", "_sandbox_context.json")
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[-12000:],
                "stderr": (proc.stderr or "")[-6000:],
                "created_files": new_files,
                "work_dir": work_dir,
                "elapsed_ms": elapsed_ms,
                "temp_owned": owned_tmp,
            }
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "ok": False,
                "returncode": -9,
                "stdout": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
                "stderr": f"Sandbox script timed out after {self.timeout_seconds}s.",
                "created_files": [],
                "work_dir": work_dir,
                "elapsed_ms": elapsed_ms,
                "temp_owned": owned_tmp,
            }
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": f"Sandbox execution error: {exc}",
                "created_files": [],
                "work_dir": work_dir,
                "elapsed_ms": elapsed_ms,
                "temp_owned": owned_tmp,
            }

    @staticmethod
    def _scan_files(root_dir: str) -> List[str]:
        found: List[str] = []
        for cur_root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if d != ".cache" and d != "__pycache__"]
            for fn in files:
                found.append(os.path.abspath(os.path.join(cur_root, fn)))
        return found
