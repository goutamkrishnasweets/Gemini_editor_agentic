"""
Phase_2 / 06_ffmpeg_synthesis.py
================================
Step 6: Gemini Call 3 — FFmpeg Master Director Synthesis.
Receives targeted keyframe images + full clip intelligence + selected BGM.
Generates complex FFmpeg filtergraph recipe and saves editing_plan to ClipIntelligenceStore.

Selective Fallback:
  Triggers MusicDrivenEditor (offline psycho-acoustic DSP engine) ONLY IF Gemini API fails
  due to HTTP 503 Service Unavailable, 429 Quota Exhaustion across all vanguard models,
  or Expired / Invalid API Keys.
"""

import os
import sys
import logging
import subprocess
from typing import Dict, Any, Optional, List, Union

logger = logging.getLogger("Phase2.Step06")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from Gemini_Modules.gemini_ffmpeg_synthesis import GeminiFFmpegEngine


def _is_api_outage_or_key_error(err: Any) -> bool:
    """
    Returns True ONLY IF error is caused by:
      - 503 Service Unavailable / Overloaded
      - 401 / 403 Invalid / Expired API Key / Authentication failure
      - Network connection outage
    Note: 429 rate limits are handled by model vanguard rotation and do NOT trigger fallback.
    """
    err_str = str(err).lower()
    keywords = [
        "503", "service unavailable", "overloaded",
        "401", "403", "api_key", "apikey", "invalid api key", "expired",
        "authentication", "permissiondenied", "unauthenticated", "credential",
        "connection error", "connecttimeout", "network"
    ]
    return any(kw in err_str for kw in keywords)


def _run_music_driven_fallback(
    video_path: str,
    output_path: str,
    selected_bgm_path: Optional[str] = None,
    micro_shots: Optional[List[Dict[str, Any]]] = None,
    bpm: float = 120.0,
    target_duration: float = 15.0,
    extra_inputs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Offline DSP fallback using FFmpegCommandGenerator single-pass synthesis when Gemini Call 3 API is unavailable.
    """
    logger.info(f"🎧 [STEP 06 FALLBACK] Activating single-pass offline DSP engine for: {os.path.basename(video_path)}")
    try:
        from Gemini_Modules.gemini_ffmpeg_synthesis import FFmpegCommandGenerator
        gen = FFmpegCommandGenerator()
        synth_inputs = dict(extra_inputs) if extra_inputs else {}
        synth_inputs.setdefault("micro_shots", micro_shots or [])
        fallback_plan = gen.build_single_pass_filtergraph(
            input_path=video_path,
            output_path=output_path,
            bgm_path=selected_bgm_path,
            extra_inputs=synth_inputs,
            gemini_operations=[]
        )
        cmd = fallback_plan["cmd_list"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            logger.info(f"✅ [STEP 06 FALLBACK SUCCESS] Rendered fallback master reel -> {output_path} ({os.path.getsize(output_path)} bytes)")
            return {"status": "SUCCESS", "mode": "DSP_FALLBACK", "output_path": output_path}
        else:
            err_msg = res.stderr[:300] if res.stderr else "Output missing or empty stub"
            logger.error(f"❌ [STEP 06 FALLBACK FAILED] FFmpeg fallback error: {err_msg}")
            return {"status": "FAILED", "mode": "DSP_FALLBACK", "error": err_msg}
    except Exception as e:
        logger.error(f"❌ [STEP 06 FALLBACK EXCEPTION] {e}")
        return {"status": "FAILED", "mode": "DSP_FALLBACK", "error": str(e)}


def _apply_creative_brief_to_shots(
    micro_shots: Optional[List[Dict[str, Any]]],
    forensic_context: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Auto-Input-Only hook-first shot ordering:
    When Forensic Analyzer located `matched_creative_shots` for an Auto-Input
    `creative_brief`, promotes the `hook` shot into the opening 0-3s position
    and merges remaining matched shots before generic rhythm micro_shots.
    Manual Input (no creative_brief) returns micro_shots completely unchanged.
    """
    base_shots = list(micro_shots or [])
    if not isinstance(forensic_context, dict) or not forensic_context.get("creative_brief"):
        return base_shots

    matched = forensic_context.get("matched_creative_shots") or []
    if not isinstance(matched, list) or not matched:
        return base_shots

    hooks = [s for s in matched if str(s.get("role", "")).lower() == "hook"]
    others = [s for s in matched if str(s.get("role", "")).lower() != "hook"]
    ordered_creative: List[Dict[str, Any]] = []

    for sh in hooks + others:
        try:
            st = float(sh.get("start", 0.0))
            en = float(sh.get("end", st + 2.0))
            if str(sh.get("role", "")).lower() == "hook" and (en - st) > 3.0:
                en = round(st + 3.0, 3)
            if en > st:
                ordered_creative.append({
                    "start": round(st, 3),
                    "end": round(en, 3),
                    "_section": sh.get("role", "hook"),
                    "score": float(sh.get("score", 0.95)),
                    "reason": sh.get("reason", ""),
                })
        except (ValueError, TypeError):
            continue

    if not ordered_creative:
        return base_shots

    # Append non-overlapping micro_shots so timeline stays rich
    merged = list(ordered_creative)
    for ms in base_shots:
        try:
            ms_st = float(ms.get("start", 0.0))
            ms_en = float(ms.get("end", 0.0))
        except (ValueError, TypeError):
            continue
        overlaps = any(
            min(ms_en, c["end"]) - max(ms_st, c["start"]) > 0.5
            for c in merged
        )
        if not overlaps and ms_en > ms_st:
            merged.append(ms)
    return merged


def synthesize_editing_plan(
    video_path: str,
    output_path: str,
    selected_bgm_path: Optional[str] = None,
    forensic_context: Optional[Dict[str, Any]] = None,
    micro_shots: Optional[List[Dict[str, Any]]] = None,
    target_duration: float = 15.0,
    audio_start_offset: float = 0.0,
    user_edit_directive: Optional[str] = None,
    intent_vector: Optional[Dict[str, Any]] = None,
    requestor_chat_id: Optional[Union[int, str]] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes Gemini Call 3 to synthesize FFmpeg filtergraph plan.
    Falls back to MusicDrivenEditor DSP engine ONLY IF API fails due to 503, 429, or expired API Key.
    """
    logger.info(f"🎬 [STEP 06] Running Gemini Call 3 FFmpeg Synthesis for: {os.path.basename(video_path)}")

    if not api_key and requestor_chat_id:
        try:
            from Telegram_Storage_Modules.telegram_user_manager import get_user_gemini_key
            api_key = get_user_gemini_key(requestor_chat_id)
        except Exception as _k_err:
            logger.debug(f"User gemini key lookup notice: {_k_err}")

    engine = GeminiFFmpegEngine(api_key=api_key)
    route_params = (forensic_context or {}).get("route_params", {})
    lyric_intel = (forensic_context or {}).get("lyric_intel", {})
    creative_brief = (forensic_context or {}).get("creative_brief")
    bpm = (route_params.get("bpm") or lyric_intel.get("tempo_bpm") or 120.0)
    emotion = lyric_intel.get("dominant_emotion", "hype")

    # Enforce Auto-Input Creative Planner hook-first shot ordering (no-op on Manual Input)
    if creative_brief:
        micro_shots = _apply_creative_brief_to_shots(micro_shots, forensic_context)

    shot_plan_text = ""
    if micro_shots:
        shot_plan_text = f"\n\n### RTB BEAT-SNAPPED SHOT PLAN (AUTHORITATIVE CUT WINDOWS — USE THESE EXPLICITLY):\n"
        shot_plan_text += f"BGM Track: {os.path.basename(selected_bgm_path or '')} | BPM: {bpm:.1f} | Emotion: {emotion}\n"
        shot_plan_text += f"INSTRUCTION: Generate a 'trim' operation for EACH shot window below, then a 'concat' operation to join them in sequence:\n"
        for i, shot in enumerate(micro_shots):
            st = float(shot.get("start", 0.0))
            en = float(shot.get("end", 0.0))
            sec = shot.get("_section", "verse")
            sc = shot.get("score", 0.8)
            shot_plan_text += f"  - Shot {i+1}: start_time={st:.3f}s, end_time={en:.3f}s (duration={en-st:.3f}s) | section={sec} | score={sc}\n"

    creative_brief_text = ""
    if isinstance(creative_brief, dict):
        creative_brief_text = (
            "\n\n### AUTO-INPUT CREATIVE PLANNER BRIEF (HIGHEST EDITORIAL PRIORITY):\n"
            f"Target: {creative_brief.get('target_keyword', '')} | Angle: {creative_brief.get('story_angle', '')}\n"
            f"Opening 0-3s Hook Visual: {creative_brief.get('first_3s_visual_directive', '')}\n"
            f"Spoken Hook Line: \"{creative_brief.get('hook_line', '')}\"\n"
            f"Enforced Tools: {creative_brief.get('enforced_feature_flags', {})}\n"
        )

    user_req = (
        f"Master rhythm edit for video intent '{(forensic_context or {}).get('intent', 'viral_reel')}', "
        f"visual tone '{(forensic_context or {}).get('tone', 'aspirational')}', "
        f"BGM '{os.path.basename(selected_bgm_path or '')}' at {bpm:.0f} BPM ({emotion}). "
        f"Target duration: {target_duration}s."
        + creative_brief_text
        + shot_plan_text
    )

    if user_edit_directive:
        _iv = intent_vector or {}
        preserve_music  = _iv.get("preserve_music",  False)
        preserve_cuts   = _iv.get("preserve_cuts",   False)
        intent_class    = _iv.get("intent_class",    "unclear")
        action_desc     = _iv.get("action_description", user_edit_directive)
        confidence      = float(_iv.get("confidence", 0.0))

        # ── SEMANTIC INTENT ROUTING (replaces hardcoded keyword match) ──────
        # Surgical = any preserve flag set OR intent is clearly targeted fix
        is_surgical = (
            preserve_music or preserve_cuts
            or intent_class in ("surgical_watermark_fix", "preserve_all", "color_grade")
        )

        if is_surgical:
            preserve_parts = []
            if preserve_music: preserve_parts.append("BGM track")
            if preserve_cuts:  preserve_parts.append("cut timing")
            preserve_str = " & ".join(preserve_parts) if preserve_parts else "existing edits"
            user_req += (
                f"\n\n🔒 SURGICAL HUMAN RE-EDIT DIRECTIVE (PRESERVE EXISTING EDITS):\n"
                f"Intent: {action_desc} (confidence: {confidence:.0%})\n"
                f"Original words: \"{user_edit_directive}\"\n"
                f"STRICT INSTRUCTION: LOCK {preserve_str}. DO NOT change the selected BGM or re-cut shots. "
                f"ONLY apply the targeted fix: {intent_class.replace('_', ' ')}."
            )
        else:
            user_req += (
                f"\n\n⚡ HUMAN RE-EDIT DIRECTIVE:\n"
                f"Intent: {action_desc} (confidence: {confidence:.0%})\n"
                f"Original words: \"{user_edit_directive}\"\n"
                f"Apply world-class editor corrections fully matching the user's directive."
            )

    extra_inputs = {}
    extra_inputs["target_duration"] = target_duration
    if audio_start_offset > 0.0:
        extra_inputs["audio_start_offset"] = audio_start_offset
        extra_inputs["audio_start_time"] = audio_start_offset
        logger.info(f"🎧 [STEP 06] Cueing BGM start offset: {audio_start_offset:.2f}s")
    clean_uid = None
    if requestor_chat_id is not None and str(requestor_chat_id).strip():
        clean_uid = str(requestor_chat_id).strip()
    if not clean_uid and forensic_context:
        clean_uid = str(forensic_context.get("requestor_chat_id") or forensic_context.get("user_id") or "").strip() or None

    if clean_uid:
        extra_inputs["requestor_chat_id"] = clean_uid
        extra_inputs["user_id"] = clean_uid
        try:
            from Telegram_Storage_Modules.telegram_user_manager import get_user_branding
            extra_inputs["brand_text"] = get_user_branding(clean_uid)
        except Exception as _b_err:
            logger.debug(f"User branding lookup notice: {_b_err}")
            extra_inputs["brand_text"] = ""
    else:
        # Strictly no user context -> no branding watermark
        extra_inputs["brand_text"] = ""

    if user_edit_directive:
        extra_inputs["user_edit_directive"] = user_edit_directive
    if micro_shots:
        extra_inputs["micro_shots"] = micro_shots
        extra_inputs["rtb_timeline"] = micro_shots
    if forensic_context and forensic_context.get("lyric_intel"):
        extra_inputs["lyric_intel"] = forensic_context["lyric_intel"]
    if route_params:
        extra_inputs["route_params"] = route_params
    if isinstance(creative_brief, dict):
        extra_inputs["creative_brief"] = creative_brief

    if forensic_context:
        # Pass inpainted_upfront flag explicitly to prevent duplicate delogo runs
        if forensic_context.get("inpainted_upfront"):
            extra_inputs["inpainted_upfront"] = True

        # IMPORTANT: forensic_context["watermarks"] is an INTEGER COUNT (e.g. 1, 2).
        # We MUST only pass actual {x, y, w, h} coordinate dicts.
        # Never pass the integer count — it breaks build_single_pass_filtergraph().
        _raw_wm = (
            forensic_context.get("watermark_boxes") or
            (forensic_context.get("visual_context") or {}).get("watermarks")
        )
        wm_boxes = _raw_wm if isinstance(_raw_wm, list) and len(_raw_wm) > 0 else None
        if wm_boxes:
            extra_inputs["watermark_boxes"] = wm_boxes
        if forensic_context.get("force_multipass"):
            extra_inputs["force_multipass"] = True
        if forensic_context.get("synthesis_mode"):
            extra_inputs["synthesis_mode"] = forensic_context["synthesis_mode"]

    # If no external BGM track is available, retrieve clip's clean continuous extracted audio from Telegram Vault
    if not selected_bgm_path or not os.path.exists(selected_bgm_path):
        clip_dir = os.path.dirname(video_path)
        clean_sc = os.path.basename(clip_dir).replace("manual_", "")
        try:
            from Telegram_Storage_Modules.telegram_vault_indexer import TelegramVaultIndexer
            selected_bgm_path = TelegramVaultIndexer().hydrate_extracted_audio_from_vault(clean_sc, dest_dir=clip_dir)
        except Exception:
            pass
        if selected_bgm_path and os.path.isfile(selected_bgm_path):
            logger.info(f"🎙️ [STEP 06] Using clean continuous extracted audio from Telegram Vault as track: {selected_bgm_path}")

    if selected_bgm_path and os.path.exists(selected_bgm_path):
        extra_inputs["audio"] = selected_bgm_path
        extra_inputs["music"] = selected_bgm_path
        extra_inputs["bgm"] = selected_bgm_path
        logger.info(f"🎵 [STEP 06 AUDIO PROPAGATION] Wired audio track into extra_inputs: {os.path.basename(selected_bgm_path)}")

    # Primary Open Creative Gemini Director (active by default; set ENABLE_GEMINI_DIRECTOR=false to bypass)
    director_enabled = (
        os.getenv("DISABLE_GEMINI_DIRECTOR", "").strip().lower() not in ("1", "true", "yes", "on")
        and os.getenv("ENABLE_GEMINI_DIRECTOR", "true").strip().lower() not in ("0", "false", "no", "off")
    )
    if director_enabled:
        try:
            from Gemini_Modules.gemini_director import GeminiDirector
            logger.info("🎬 [STEP 06 DIRECTOR] Running Primary GeminiDirector (Python/OpenCV compute + open FFmpeg)...")
            director_res = GeminiDirector(api_key=api_key).direct_and_render(
                video_path=video_path,
                output_path=output_path,
                bgm_path=selected_bgm_path,
                forensic_context=forensic_context,
                micro_shots=micro_shots,
                target_duration=target_duration,
                user_directive=user_edit_directive,
                extra_inputs=extra_inputs,
            )
            if director_res and director_res.get("status") == "EXECUTED" and os.path.exists(output_path):
                logger.info(f"✓ [STEP 06 DIRECTOR SUCCESS] Concept: {director_res.get('creative_concept', '')[:80]}")
                return director_res
            logger.warning(f"⚠️ [STEP 06 DIRECTOR] Falling back to legacy synthesis: {(director_res or {}).get('error', '')}")
        except Exception as _dir_err:
            logger.warning(f"⚠️ [STEP 06 DIRECTOR] Exception caught, falling back smoothly: {_dir_err}")

    try:
        synthesis_result = engine.run_full_pipeline(
            user_request=user_req,
            input_video_path=video_path,
            output_video_path=output_path,
            audio_path=selected_bgm_path,
            forensic_context=forensic_context,
            extra_inputs=extra_inputs,
        )
        if synthesis_result and synthesis_result.get("status") in ("SUCCESS", "EXECUTED") and os.path.exists(output_path):
            logger.info(f"✓ [STEP 06 SUCCESS] Master FFmpeg synthesis complete -> {synthesis_result.get('status')}")
            return synthesis_result
        elif synthesis_result and synthesis_result.get("status") in ("FAILED", "ERROR"):
            err_msg = str(synthesis_result.get("error", ""))
            if _is_api_outage_or_key_error(err_msg):
                raise RuntimeError(f"API Outage/Key Error: {err_msg}")
            return synthesis_result
        return synthesis_result
    except Exception as gemini_err:
        if _is_api_outage_or_key_error(gemini_err):
            logger.warning(f"⚠️ [STEP 06 FALLBACK] API Key / 503 / Quota Failure detected ({gemini_err}). Activating MusicDrivenEditor offline DSP fallback...")
            return _run_music_driven_fallback(
                video_path=video_path,
                output_path=output_path,
                selected_bgm_path=selected_bgm_path,
                micro_shots=micro_shots,
                bpm=bpm,
                target_duration=target_duration,
                extra_inputs=extra_inputs,
            )
        else:
            logger.error(f"❌ [STEP 06 FAILED] Gemini Call 3 exception (non-API error): {gemini_err}")
            raise
