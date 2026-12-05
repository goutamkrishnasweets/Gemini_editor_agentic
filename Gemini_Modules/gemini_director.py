"""
Gemini_Modules/gemini_director.py
=================================
Open Creative Video Director (Section 2 of the Agentic Pipeline).

Instead of confining Gemini inside `GEMINI_FFMPEG_SCHEMA`'s fixed 27-enum box,
Gemini acts as an unconstrained Video Director + Motion Graphics Engineer:
  1. Receives deterministic pre-probed media facts (`ffprobe`, OpenCV scene cuts,
     audio beats, `creative_brief`, `watermark_boxes`, `micro_shots`).
  2. Optionally runs a tiny Python / OpenCV / Pillow / ASS script inside
     `PythonCalcSandbox` (secret-scrubbed) to compute exact cut timestamps,
     `xfade` offsets, and generate real motion-graphic overlays (`.png`, `.ass`).
  3. Synthesizes an expressive FFmpeg `-filter_complex` pipeline using those
     computed timestamps & overlay assets (max 1-2 creative calls).
  4. On FFmpeg `stderr` failure, feeds the exact error line back to Gemini
     for 1 targeted self-heal retry before falling back safely.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional

from Gemini_Modules.python_calc_sandbox import (
    PythonCalcSandbox,
    detect_scene_cuts_cv,
    ensure_even_dims,
    probe_audio_beats,
    probe_media,
)

logger = logging.getLogger("gemini_director")

try:
    from Gemini_Modules.gemini_router_module.gemini_governor import gemini_router
    _HAS_ROUTER = True
except ImportError:
    gemini_router = None
    _HAS_ROUTER = False


def _extract_json_obj(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


_DIRECTOR_PLAN_PROMPT = """\
You are an Elite Video Director and Motion-Graphics FFmpeg Engineer creating a vertical (1080x1920) short/reel.
Unlike rigid template editors, you have FULL creative control over FFmpeg `-filter_complex`, color grading
(`eq`, `curves`, `colorbalance`, `vignette`), kinetic motion graphics (via Pillow PNGs / ASS animated subtitles),
speed ramps, beat-synced flash/zoom transitions, and audio ducking/mixing.

SOURCE FACTS (PRE-COMPUTED DETERMINISTICALLY — DO NOT GUESS):
{facts_json}

RULES:
1. If you want exact OpenCV motion/brightness math, `compute_xfade_offsets(...)`, Pillow transparent PNG
   motion graphics (titles, progress bars, badge cards, callouts), or animated `.ass` subtitles generated
   BEFORE FFmpeg runs, put Python code in `"prep_python_script"`:
   - Write generated files inside `os.environ["AMTCE_WORK_DIR"]` (or current working directory `.`).
   - Print a small JSON summary to stdout so it is visible if needed.
   - Helpers already imported in your script: `probe_media`, `detect_scene_cuts_cv`, `probe_audio_beats`,
     `probe_speech_boundaries`, `compute_xfade_offsets`, `ensure_even_dims`, plus `SANDBOX_CONTEXT`.
2. Set `"await_calc_before_ffmpeg": true` ONLY if you need to read `prep_python_script`'s stdout numbers
   before writing your `filter_complex`. Otherwise set `false` and provide `filter_complex` now (1-call fast path!).
3. Stream placeholders available in `extra_inputs` / `filter_complex`:
   - Input `[0:v]` / `[0:a]` = main source video (`{VIDEO_PATH}`)
   - Additional inputs listed in `"extra_input_paths"` (relative to `AMTCE_WORK_DIR`, or `{BGM_PATH}`) become `[1:v]` / `[1:a]`, `[2:v]`, ... in exact list order.
4. Always produce final video stream label `[vout]` (even width x height, `yuv420p`) and final audio stream label `[aout]` when audio exists (or omit `[aout]` if none).
   Never reference `[0:a]` if `video_probe.has_audio` is `false`!

Return ONLY valid JSON:
{
  "creative_concept": "<short concept summary>",
  "prep_python_script": "<optional Python code or empty string>",
  "await_calc_before_ffmpeg": false,
  "extra_input_paths": ["{BGM_PATH}"],
  "filter_complex": "<valid ffmpeg filter_complex ending with [vout] and optional [aout]>",
  "map_video": "[vout]",
  "map_audio": "[aout]"
}
"""


_DIRECTOR_FINALIZE_PROMPT = """\
Your `prep_python_script` just ran inside the sandbox. Use its EXACT computed numbers and created files below
to produce the final FFmpeg `-filter_complex` pipeline.

SOURCE FACTS:
{facts_json}

SANDBOX STDOUT:
{sandbox_stdout}

CREATED FILES IN WORK_DIR:
{created_files}

Return ONLY valid JSON:
{{
  "extra_input_paths": ["relative_or_placeholder_paths_in_order"],
  "filter_complex": "<valid ffmpeg filter_complex ending with [vout] and optional [aout]>",
  "map_video": "[vout]",
  "map_audio": "[aout]"
}}
"""


_DIRECTOR_HEAL_PROMPT = """\
Your FFmpeg render failed. Fix ONLY what broke based on the exact stderr below.

COMMAND INPUTS:
{inputs_json}

FILTER_COMPLEX THAT FAILED:
{filter_complex}

FFMPEG STDERR:
{stderr}

Common fixes:
- Do not reference `[0:a]` when main video has no audio stream (`has_audio={has_audio}`).
- Ensure all dimensions are even (`setsar=1`, `scale=1080:1920`).
- Verify `extra_input_paths` indices `[1]`, `[2]`, ... match the list length.
- Fix `.ass` / font / escaping syntax errors cleanly.

Return ONLY valid JSON:
{{
  "extra_input_paths": [],
  "filter_complex": "<fixed filter_complex>",
  "map_video": "[vout]",
  "map_audio": "[aout]"
}}
"""


class GeminiDirector:
    """
    Open Creative Video Director powered by Gemini + PythonCalcSandbox + self-healing FFmpeg.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        sandbox_timeout: int = 20,
        ffmpeg_timeout: int = 180,
    ):
        self.api_key = api_key
        self.sandbox = PythonCalcSandbox(timeout_seconds=sandbox_timeout)
        self.ffmpeg_timeout = max(30, int(ffmpeg_timeout))

    def collect_media_facts(
        self,
        video_path: str,
        bgm_path: Optional[str] = None,
        forensic_context: Optional[Dict[str, Any]] = None,
        micro_shots: Optional[List[Dict[str, Any]]] = None,
        target_duration: float = 15.0,
        user_directive: Optional[str] = None,
        extra_inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fast deterministic extraction (0 LLM calls) using ffprobe, OpenCV, and BeatEngine."""
        v_probe = probe_media(video_path)
        scenes = detect_scene_cuts_cv(video_path)
        beats = probe_audio_beats(bgm_path if (bgm_path and os.path.isfile(bgm_path)) else video_path)
        bgm_probe = probe_media(bgm_path) if (bgm_path and os.path.isfile(bgm_path)) else {"exists": False}

        fc = forensic_context or {}
        ei = extra_inputs or {}
        return {
            "video_path": os.path.abspath(video_path),
            "bgm_path": os.path.abspath(bgm_path) if (bgm_path and os.path.isfile(bgm_path)) else None,
            "target_duration_s": round(float(target_duration or 15.0), 2),
            "audio_start_offset_s": round(float(ei.get("audio_start_offset") or ei.get("audio_start_time") or 0.0), 3),
            "brand_text": ei.get("brand_text") or "",
            "target_canvas": {"width": 1080, "height": 1920},
            "video_probe": v_probe,
            "bgm_probe": bgm_probe,
            "opencv_scene_cuts_s": scenes.get("cuts_s", [0.0]),
            "audio_beats": beats,
            "micro_shots": micro_shots or [],
            "intent": fc.get("intent"),
            "tone": fc.get("tone"),
            "watermark_boxes": ei.get("watermark_boxes") or fc.get("watermark_boxes") or [],
            "creative_brief": ei.get("creative_brief") or fc.get("creative_brief"),
            "lyric_intel": ei.get("lyric_intel") or fc.get("lyric_intel"),
            "user_directive": user_directive,
        }

    def direct_and_render(
        self,
        video_path: str,
        output_path: str,
        bgm_path: Optional[str] = None,
        forensic_context: Optional[Dict[str, Any]] = None,
        micro_shots: Optional[List[Dict[str, Any]]] = None,
        target_duration: float = 15.0,
        user_directive: Optional[str] = None,
        extra_inputs: Optional[Dict[str, Any]] = None,
        gemini_call_fn: Optional[Callable[[str], Optional[str]]] = None,
        ffmpeg_runner_fn: Optional[Callable[[List[str]], subprocess.CompletedProcess]] = None,
    ) -> Dict[str, Any]:
        """
        Executes the full open creative editing pipeline:
          1. Pre-probe facts deterministically (0 Gemini calls).
          2. Gemini Call 1: creative concept + optional prep_python_script + filter_complex.
          3. Run prep_python_script in secret-scrubbed PythonCalcSandbox (if supplied).
          4. Gemini Call 2 (ONLY if await_calc_before_ffmpeg=True): emit filter_complex from computed values.
          5. Execute FFmpeg; if non-zero stderr, run at most 1 targeted self-heal retry.
          6. Validate output via `probe_media(output_path)`.
        """
        if not video_path or not os.path.isfile(video_path):
            return {"status": "FALLBACK_REQUIRED", "error": f"Input video missing on disk: {video_path}"}

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        work_dir = tempfile.mkdtemp(prefix="gemini_director_")
        facts = self.collect_media_facts(
            video_path=video_path,
            bgm_path=bgm_path,
            forensic_context=forensic_context,
            micro_shots=micro_shots,
            target_duration=target_duration,
            user_directive=user_directive,
            extra_inputs=extra_inputs,
        )

        # Call 1: Initial Creative Direction
        prompt1 = _DIRECTOR_PLAN_PROMPT.replace("{facts_json}", json.dumps(facts, indent=2, default=str))
        raw1 = self._call_gemini(prompt1, gemini_call_fn=gemini_call_fn)
        plan = _extract_json_obj(raw1) if raw1 else None
        if not isinstance(plan, dict):
            return {"status": "FALLBACK_REQUIRED", "error": "Gemini director returned unparseable plan.", "work_dir": work_dir}

        # Optional Sandbox Math / Motion-Graphics Pass (0 extra Gemini calls unless await_calc_before_ffmpeg=True)
        sandbox_res: Optional[Dict[str, Any]] = None
        prep_code = (plan.get("prep_python_script") or "").strip()
        if prep_code:
            sandbox_res = self.sandbox.run_script(
                code=prep_code,
                work_dir=work_dir,
                context_vars=facts,
            )
            logger.info(
                "🧪 [DIRECTOR SANDBOX] ok=%s (%dms), created=%d asset(s)",
                sandbox_res.get("ok"),
                sandbox_res.get("elapsed_ms", 0),
                len(sandbox_res.get("created_files") or []),
            )

        # Call 2 (only if Gemini explicitly requested computed stdout before writing filter_complex)
        if plan.get("await_calc_before_ffmpeg") or not (plan.get("filter_complex") or "").strip():
            prompt2 = _DIRECTOR_FINALIZE_PROMPT.format(
                facts_json=json.dumps(facts, indent=2, default=str),
                sandbox_stdout=(sandbox_res or {}).get("stdout", "(no sandbox script executed)"),
                created_files=json.dumps((sandbox_res or {}).get("created_files", [])),
            )
            raw2 = self._call_gemini(prompt2, gemini_call_fn=gemini_call_fn)
            plan2 = _extract_json_obj(raw2) if raw2 else None
            if isinstance(plan2, dict) and (plan2.get("filter_complex") or "").strip():
                plan.update(plan2)

        filter_complex = (plan.get("filter_complex") or "").strip()
        if not filter_complex:
            return {
                "status": "FALLBACK_REQUIRED",
                "error": "No filter_complex synthesized by Gemini director.",
                "sandbox_result": sandbox_res,
                "work_dir": work_dir,
            }

        # Execute FFmpeg + up to 1 stderr self-heal retry
        has_audio = bool(facts["video_probe"].get("has_audio"))
        extra_paths = self._resolve_extra_inputs(plan.get("extra_input_paths") or [], bgm_path=bgm_path, work_dir=work_dir)
        map_v = plan.get("map_video") or "[vout]"
        map_a = plan.get("map_audio")

        attempt_ok, stderr_text, cmd = self._run_ffmpeg(
            video_path=video_path,
            output_path=output_path,
            extra_inputs=extra_paths,
            filter_complex=self._resolve_placeholders(filter_complex, video_path=video_path, bgm_path=bgm_path, work_dir=work_dir),
            map_video=map_v,
            map_audio=map_a,
            has_source_audio=has_audio or bool(bgm_path),
            ffmpeg_runner_fn=ffmpeg_runner_fn,
        )

        self_healed = False
        if not attempt_ok:
            logger.warning("⚠️ [DIRECTOR FFMPEG] Render attempt 1 failed; invoking 1 self-heal retry with stderr.")
            heal_prompt = _DIRECTOR_HEAL_PROMPT.format(
                inputs_json=json.dumps([video_path] + extra_paths),
                filter_complex=filter_complex,
                stderr=(stderr_text or "")[-2000:],
                has_audio=has_audio,
            )
            raw_heal = self._call_gemini(heal_prompt, gemini_call_fn=gemini_call_fn)
            healed = _extract_json_obj(raw_heal) if raw_heal else None
            if isinstance(healed, dict) and (healed.get("filter_complex") or "").strip():
                healed_extras = self._resolve_extra_inputs(
                    healed.get("extra_input_paths") if healed.get("extra_input_paths") is not None else extra_paths,
                    bgm_path=bgm_path,
                    work_dir=work_dir,
                )
                attempt_ok, stderr_text, cmd = self._run_ffmpeg(
                    video_path=video_path,
                    output_path=output_path,
                    extra_inputs=healed_extras,
                    filter_complex=self._resolve_placeholders(healed["filter_complex"], video_path=video_path, bgm_path=bgm_path, work_dir=work_dir),
                    map_video=healed.get("map_video") or "[vout]",
                    map_audio=healed.get("map_audio"),
                    has_source_audio=has_audio or bool(bgm_path),
                    ffmpeg_runner_fn=ffmpeg_runner_fn,
                )
                self_healed = attempt_ok

        out_probe = probe_media(output_path) if attempt_ok else {"exists": False}
        if attempt_ok and out_probe.get("exists") and float(out_probe.get("duration") or 0.0) >= 0.5:
            w, h = ensure_even_dims(out_probe.get("width") or 1080, out_probe.get("height") or 1920)
            return {
                "status": "EXECUTED",
                "output_path": os.path.abspath(output_path),
                "creative_concept": plan.get("creative_concept", ""),
                "self_healed": self_healed,
                "sandbox_result": sandbox_res,
                "output_probe": {**out_probe, "even_dims": [w, h]},
                "command": cmd,
                "work_dir": work_dir,
            }

        return {
            "status": "FALLBACK_REQUIRED",
            "error": f"Director render did not produce valid output. stderr={(stderr_text or '')[-500:]}",
            "sandbox_result": sandbox_res,
            "work_dir": work_dir,
        }

    def _call_gemini(
        self,
        prompt: str,
        gemini_call_fn: Optional[Callable[[str], Optional[str]]] = None,
    ) -> Optional[str]:
        if gemini_call_fn is not None:
            return gemini_call_fn(prompt)
        if _HAS_ROUTER and gemini_router is not None:
            try:
                return gemini_router.generate(
                    task_type="creative",
                    prompt=prompt,
                    module_name="gemini_director",
                    gen_config={"temperature": 0.25},
                    api_key=self.api_key,
                )
            except Exception as exc:
                logger.warning("⚠️ [GEMINI DIRECTOR] Router call failed: %s", exc)
        return None

    @staticmethod
    def _resolve_placeholders(text: str, video_path: str, bgm_path: Optional[str], work_dir: str) -> str:
        resolved = text.replace("{VIDEO_PATH}", video_path.replace("\\", "/"))
        resolved = resolved.replace("{WORK_DIR}", work_dir.replace("\\", "/"))
        if bgm_path:
            resolved = resolved.replace("{BGM_PATH}", bgm_path.replace("\\", "/"))
        return resolved

    @staticmethod
    def _resolve_extra_inputs(paths: List[str], bgm_path: Optional[str], work_dir: str) -> List[str]:
        resolved: List[str] = []
        for raw_p in paths:
            if not isinstance(raw_p, str) or not raw_p.strip():
                continue
            p = raw_p.strip()
            if p == "{BGM_PATH}":
                if bgm_path and os.path.isfile(bgm_path):
                    resolved.append(os.path.abspath(bgm_path))
                continue
            if p == "{VIDEO_PATH}":
                continue
            p = p.replace("{WORK_DIR}", work_dir)
            if not os.path.isabs(p):
                p = os.path.join(work_dir, p)
            if os.path.isfile(p):
                resolved.append(os.path.abspath(p))
        return resolved

    def _run_ffmpeg(
        self,
        video_path: str,
        output_path: str,
        extra_inputs: List[str],
        filter_complex: str,
        map_video: str,
        map_audio: Optional[str],
        has_source_audio: bool,
        ffmpeg_runner_fn: Optional[Callable[[List[str]], subprocess.CompletedProcess]] = None,
    ):
        cmd: List[str] = ["ffmpeg", "-y", "-i", video_path]
        for extra in extra_inputs:
            cmd.extend(["-i", extra])
        cmd.extend(["-filter_complex", filter_complex, "-map", map_video])
        if map_audio and f"[{map_audio.strip('[]')}]" in filter_complex:
            cmd.extend(["-map", map_audio, "-c:a", "aac", "-b:a", "192k"])
        elif has_source_audio:
            cmd.extend(["-map", "0:a?", "-c:a", "aac", "-b:a", "192k"])

        cmd.extend([
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ])

        try:
            if ffmpeg_runner_fn is not None:
                proc = ffmpeg_runner_fn(cmd)
            else:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.ffmpeg_timeout)
            return proc.returncode == 0, (proc.stderr or ""), cmd
        except Exception as exc:
            return False, str(exc), cmd
