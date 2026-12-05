"""
Gemini_Modules/workflow_planner.py
===================================
Section-by-Section Agentic Workflow Planner & Pending-Step Ledger.

Architecture designed to preserve Gemini's creative & orchestration freedom
while respecting free-tier RPM limits (1 Gemini planning call per section,
instead of 6-10 back-and-forth tool calls per clip):

  1. Before a section starts, Gemini receives a compact snapshot of the
     `WorkflowLedger` (`artifacts`, `pending_steps`, `completed_steps`) + goal.
  2. In ONE structured call, Gemini decides the section's exact execution order
     and assigns semantic parameters (`url`, `title`, `account_id`, `schedule_times`,
     `output_title`, `manual_hint`, `media_role`, `instructions`):
       - `run_steps`   : executed immediately in Gemini's chosen order (0 extra RPM).
       - `defer_steps` : recorded in `pending_steps` (`PENDING`) so Gemini can pull
                         them into a later section whenever needed (e.g. deferring
                         raw-video Telegram vault backup until after edit succeeds).
       - `skip_steps`  : explicitly skipped (e.g. skipping download/watermark clean
                         on retry when `clean_video_path` / `wm_clean_file_id` already
                         exist in the Artifact Ledger).
  3. Mandatory sub-processes stay programmatic inside every Python tool wrapper
     (multi-user `requestor_chat_id` isolation, dedup checks, `.coords.json`
     persistence, and automatic `file_id` refresh when updated files are
     re-uploaded to Telegram Vault).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("workflow_planner")

try:
    from Gemini_Modules.gemini_router_module.gemini_governor import gemini_router
    _HAS_ROUTER = True
except ImportError:
    gemini_router = None
    _HAS_ROUTER = False


def _sanitize_title_slug(title: Optional[str]) -> str:
    if not title:
        return ""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(title).strip())
    return cleaned.strip("._")[:80]


def _extract_json_block(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


class WorkflowLedger:
    """
    Tracks clip artifacts, executed/skipped steps, and deferred PENDING steps
    across sections and retries.
    """

    def __init__(
        self,
        clip_id: Optional[str] = None,
        session_id: Optional[str] = None,
        requestor_chat_id: Optional[str] = None,
        clip_dir: Optional[str] = None,
    ):
        self.clip_id = clip_id or ""
        self.session_id = session_id or ""
        self.requestor_chat_id = str(requestor_chat_id).strip() if requestor_chat_id else None
        self.artifacts: Dict[str, Any] = {
            "url": None,
            "title": None,
            "clip_dir": clip_dir,
            "raw_video_path": None,
            "clean_video_path": None,
            "master_video_path": None,
            "audio_path": None,
            "hero_cover_path": None,
            "raw_video_file_id": None,
            "wm_clean_file_id": None,
            "processed_file_id": None,
            "watermark_boxes": [],
        }
        self.pending_steps: List[Dict[str, Any]] = []
        self.completed_steps: List[Dict[str, Any]] = []
        self.skipped_steps: List[Dict[str, Any]] = []

    def add_pending(
        self,
        fn: str,
        params: Optional[Dict[str, Any]] = None,
        reason: str = "",
        step_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Adds or updates a deferred PENDING step without duplicating identical entries."""
        params = dict(params or {})
        for existing in self.pending_steps:
            if existing.get("status") == "PENDING" and existing.get("fn") == fn and existing.get("params") == params:
                if reason:
                    existing["reason"] = reason
                return existing

        entry = {
            "step_id": step_id or f"pend_{uuid.uuid4().hex[:8]}",
            "fn": fn,
            "params": params,
            "reason": reason,
            "status": "PENDING",
            "created_at": time.time(),
        }
        self.pending_steps.append(entry)
        return entry

    def mark_pending_completed(self, step_id: str, result: Optional[Dict[str, Any]] = None) -> bool:
        for entry in self.pending_steps:
            if entry.get("step_id") == step_id:
                entry["status"] = "COMPLETED"
                entry["completed_at"] = time.time()
                if result is not None:
                    entry["result"] = result
                return True
        return False

    def get_pending(self, fn_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            p for p in self.pending_steps
            if p.get("status") == "PENDING" and (not fn_filter or p.get("fn") == fn_filter)
        ]

    def summary_for_llm(self) -> Dict[str, Any]:
        """Compact state snapshot safe for prompt context (never exposes secrets)."""
        clean_artifacts = {}
        for k, v in self.artifacts.items():
            if k == "watermark_boxes":
                clean_artifacts["watermark_box_count"] = len(v or [])
            elif k.endswith("_path") and v:
                clean_artifacts[k] = {
                    "path": v,
                    "exists": os.path.isfile(v) if isinstance(v, str) else False,
                }
            elif v is not None:
                clean_artifacts[k] = v
        return {
            "clip_id": self.clip_id,
            "session_id": self.session_id,
            "artifacts": clean_artifacts,
            "pending_steps": self.get_pending(),
            "completed_step_names": [s.get("fn") for s in self.completed_steps],
            "skipped_step_names": [s.get("fn") for s in self.skipped_steps],
        }

    def sync_to_session(self, session_manager=None) -> bool:
        """Persists artifacts & pending_steps onto TelegramSessionManager if linked."""
        target = self.session_id or self.clip_id
        if not target:
            return False
        try:
            if session_manager is None:
                from Telegram_Storage_Modules.telegram_session_manager import TelegramSessionManager
                session_manager = TelegramSessionManager()
            if hasattr(session_manager, "update_workflow_state"):
                return session_manager.update_workflow_state(
                    target,
                    artifacts=self.artifacts,
                    pending_steps=self.pending_steps,
                )
        except Exception as exc:
            logger.debug("WorkflowLedger session sync notice: %s", exc)
        return False


# ── Programmatic Tool Wrappers (Gemini sets semantic params; Python enforces invariants) ──

def tool_download_video(
    ledger: WorkflowLedger,
    url: str,
    title: Optional[str] = None,
    target_platform_hint: Optional[str] = None,
    force_redownload: bool = False,
) -> Dict[str, Any]:
    """
    Downloads `url` (checking dedup / existing disk & vault cache first unless
    `force_redownload=True`) and populates `ledger.artifacts["raw_video_path"]`.
    """
    if title:
        ledger.artifacts["title"] = title
    if url:
        ledger.artifacts["url"] = url

    existing_raw = ledger.artifacts.get("raw_video_path")
    if not force_redownload and existing_raw and os.path.isfile(existing_raw) and os.path.getsize(existing_raw) > 1024:
        logger.info("♻️ [TOOL download_video] Reusing existing raw video on disk: %s", os.path.basename(existing_raw))
        return {"ok": True, "cached": True, "video_path": existing_raw, "platform": target_platform_hint}

    from Downloader_Modules.downloader import download_video
    dest_dir = ledger.artifacts.get("clip_dir")
    local_path, is_cached = download_video(
        url=url,
        custom_title=title,
        destination_dir=dest_dir,
    )
    if local_path and os.path.isfile(local_path):
        ledger.artifacts["raw_video_path"] = os.path.abspath(local_path)
        if not ledger.artifacts.get("clip_dir"):
            ledger.artifacts["clip_dir"] = os.path.dirname(os.path.abspath(local_path))
        if not ledger.clip_id:
            ledger.clip_id = os.path.basename(ledger.artifacts["clip_dir"])
        return {"ok": True, "cached": bool(is_cached), "video_path": os.path.abspath(local_path)}
    return {"ok": False, "error": f"Failed to download url={url}"}


def tool_schedule_auto_scraper(
    ledger: WorkflowLedger,
    account_id: Optional[str] = None,
    schedule_times: Optional[str] = None,
    target_title: Optional[str] = None,
    platform: str = "instagram",
) -> Dict[str, Any]:
    """
    Configures auto-scraper account & schedule using Python-enforced `requestor_chat_id`
    (Gemini cannot spoof another user's `chat_id`).
    """
    owner_uid = ledger.requestor_chat_id
    results: Dict[str, Any] = {"ok": True, "owner_chat_id": owner_uid}

    if target_title:
        ledger.artifacts["title"] = target_title
        results["target_title"] = target_title

    if account_id:
        from Downloader_Modules.scheduled_scraper_manager import add_source_account
        added = add_source_account(
            account_handle=str(account_id).strip(),
            platform=platform or "instagram",
            owner_chat_id=owner_uid,
        )
        results["account_added"] = bool(added)
        results["account_id"] = str(account_id).strip()

    if schedule_times and owner_uid:
        from Telegram_Storage_Modules.telegram_user_manager import set_user_schedule_times
        ok_sched, msg = set_user_schedule_times(owner_uid, str(schedule_times).strip())
        results["schedule_updated"] = bool(ok_sched)
        results["schedule_message"] = msg
        results["schedule_times"] = str(schedule_times).strip()

    return results


def tool_hydrate_from_vault(
    ledger: WorkflowLedger,
    identifier: Optional[str] = None,
    prefer_clean: bool = True,
) -> Dict[str, Any]:
    """
    Pulls previously saved clean or raw video from Telegram Vault so retries
    avoid re-downloading or re-inpainting from scratch.
    """
    ident = identifier or ledger.clip_id or ledger.artifacts.get("url")
    dest_dir = ledger.artifacts.get("clip_dir")
    if not ident:
        return {"ok": False, "error": "No clip identifier available for vault hydration."}

    from Telegram_Storage_Modules.telegram_vault_indexer import TelegramVaultIndexer
    vi = TelegramVaultIndexer()

    if prefer_clean:
        clean_path = vi.hydrate_clean_video_from_vault(ident, dest_dir=dest_dir)
        if clean_path and os.path.isfile(clean_path) and os.path.getsize(clean_path) > 1024:
            ledger.artifacts["clean_video_path"] = os.path.abspath(clean_path)
            return {"ok": True, "hydrated_role": "clean_video", "path": os.path.abspath(clean_path)}

    raw_path = vi.hydrate_raw_video_from_vault(ident, dest_dir=dest_dir, check_clean_first=prefer_clean)
    if raw_path and os.path.isfile(raw_path) and os.path.getsize(raw_path) > 1024:
        if "_clean" in os.path.basename(raw_path).lower():
            ledger.artifacts["clean_video_path"] = os.path.abspath(raw_path)
            return {"ok": True, "hydrated_role": "clean_video", "path": os.path.abspath(raw_path)}
        ledger.artifacts["raw_video_path"] = os.path.abspath(raw_path)
        return {"ok": True, "hydrated_role": "raw_video", "path": os.path.abspath(raw_path)}

    return {"ok": False, "error": f"No cached vault media found for '{ident}'."}


def tool_detect_and_clean_watermarks(
    ledger: WorkflowLedger,
    media_path: Optional[str] = None,
    output_title: Optional[str] = None,
    manual_hint: Optional[str] = None,
    force_reinpaint: bool = False,
) -> Dict[str, Any]:
    """
    Detects watermarks and inpaints them, preserving `.coords.json`.
    Reuses verified cached `clean_video_path` unless `force_reinpaint=True`.
    """
    existing_clean = ledger.artifacts.get("clean_video_path")
    if (
        not force_reinpaint
        and existing_clean
        and os.path.isfile(existing_clean)
        and os.path.getsize(existing_clean) > 1024
    ):
        logger.info("♻️ [TOOL watermark_clean] Reusing cached cleaned video: %s", os.path.basename(existing_clean))
        return {"ok": True, "reused_clean": True, "clean_video_path": existing_clean}

    src_path = media_path or ledger.artifacts.get("raw_video_path")
    if not src_path or not os.path.isfile(src_path):
        return {"ok": False, "error": f"Source media not found: {src_path}"}

    clip_dir = ledger.artifacts.get("clip_dir") or os.path.dirname(os.path.abspath(src_path))
    slug = _sanitize_title_slug(output_title)
    out_name = f"{slug}_clean.mp4" if slug else f"{ledger.clip_id or 'clip'}_clean.mp4"
    out_path = os.path.join(clip_dir, out_name)

    from Watermark_and_Inpainting.gemini_enhance_for_watermark import detect_watermark_from_video
    from Watermark_and_Inpainting.watermark_main import run_watermark_removal

    kw = manual_hint or ledger.artifacts.get("title") or ""
    items, _ = detect_watermark_from_video(video_path=src_path, keywords=kw)
    if isinstance(items, list):
        ledger.artifacts["watermark_boxes"] = items

    inpainted_path, _ = run_watermark_removal(
        input_path=src_path,
        output_path=out_path,
        predetected_watermarks=items if items is not None else None,
        keywords=kw,
        retry_level=1,
    )
    if inpainted_path and os.path.isfile(inpainted_path) and os.path.getsize(inpainted_path) > 1024:
        inpainted_abs = os.path.abspath(inpainted_path)
        ledger.artifacts["clean_video_path"] = inpainted_abs
        if output_title:
            ledger.artifacts["title"] = output_title
        return {
            "ok": True,
            "reused_clean": False,
            "clean_video_path": inpainted_abs,
            "watermark_boxes": len(items or []),
        }
    return {"ok": False, "error": "Watermark inpainting produced no valid output."}


def tool_send_to_telegram_vault(
    ledger: WorkflowLedger,
    file_path: Optional[str] = None,
    title: Optional[str] = None,
    media_role: str = "clean_video",
) -> Dict[str, Any]:
    """
    Uploads `file_path` to Telegram Storage Vault with `title`, and automatically
    refreshes the matching `file_id` (`raw_video_file_id`, `wm_clean_file_id`, or
    `processed_file_id`) in `TelegramSessionManager` & `AudioPoolManager` whenever
    an updated file replaces a previous version.
    """
    role = (media_role or "clean_video").lower().strip()
    if not file_path:
        if role == "raw_video":
            file_path = ledger.artifacts.get("raw_video_path")
        elif role == "master_video":
            file_path = ledger.artifacts.get("master_video_path")
        else:
            file_path = ledger.artifacts.get("clean_video_path")

    if not file_path or not os.path.isfile(file_path):
        return {"ok": False, "error": f"File for vault upload missing: role={role}, path={file_path}"}

    if title:
        ledger.artifacts["title"] = title

    from Telegram_Storage_Modules.telegram_vault_indexer import (
        TelegramVaultIndexer,
        _send_telegram_file_sync,
    )

    vi = TelegramVaultIndexer()
    clip_name = ledger.clip_id or os.path.basename(os.path.dirname(os.path.abspath(file_path)))

    # Clean source uses specialized method (syncs coords + pool_metadata + file_id automatically)
    if role == "clean_video":
        clean_fid = vi.update_inpainted_clean_source_in_vault(
            clean_video_path=file_path,
            clip_folder_name=clip_name,
            watermark_boxes=ledger.artifacts.get("watermark_boxes") or None,
        )
        if clean_fid:
            prev_fid = ledger.artifacts.get("wm_clean_file_id")
            ledger.artifacts["wm_clean_file_id"] = clean_fid
            _refresh_session_file_id(ledger, "wm_clean_file_id", clean_fid)
            return {
                "ok": True,
                "media_role": role,
                "file_id": clean_fid,
                "refreshed": bool(prev_fid and prev_fid != clean_fid),
            }
        return {"ok": False, "media_role": role, "error": "Telegram vault clean upload did not return a file_id."}

    # Raw or master video upload + mandatory file_id refresh
    storage_group_id = vi.get_storage_group_id()
    if not storage_group_id:
        return {"ok": False, "media_role": role, "error": "TELEGRAM_STORAGE_GROUP_ID is not configured."}

    tag = "[VAULT MASTER REEL]" if role == "master_video" else "[VAULT RAW SOURCE]"
    disp_slug = _sanitize_title_slug(title)
    disp_name = f"{disp_slug}_{role}.mp4" if disp_slug else os.path.basename(file_path)
    caption = f"📦 **{tag}** `{title or disp_name}`\n🆔 `{clip_name}`"

    res = _send_telegram_file_sync(
        "sendVideo",
        storage_group_id,
        "video",
        file_path,
        caption=caption,
        custom_filename=disp_name,
    )
    if not res or not isinstance(res, dict) or not res.get("ok"):
        res = _send_telegram_file_sync(
            "sendDocument",
            storage_group_id,
            "document",
            file_path,
            caption=caption,
            custom_filename=disp_name,
        )

    if res and isinstance(res, dict) and res.get("ok"):
        doc = res.get("result", {})
        new_fid = doc.get("video", {}).get("file_id") or doc.get("document", {}).get("file_id")
        if new_fid:
            fid_field = "processed_file_id" if role == "master_video" else "raw_video_file_id"
            prev_fid = ledger.artifacts.get(fid_field)
            ledger.artifacts[fid_field] = new_fid
            _refresh_session_file_id(ledger, fid_field, new_fid)
            return {
                "ok": True,
                "media_role": role,
                "file_id": new_fid,
                "refreshed": bool(prev_fid and prev_fid != new_fid),
            }

    return {"ok": False, "media_role": role, "error": "Telegram vault upload failed."}


def _refresh_session_file_id(ledger: WorkflowLedger, field_name: str, new_file_id: str) -> None:
    """Mandatory sub-process: refreshes session file_id after re-upload/update."""
    target = ledger.session_id or ledger.clip_id
    if not target or not new_file_id:
        return
    try:
        from Telegram_Storage_Modules.telegram_session_manager import TelegramSessionManager
        sm = TelegramSessionManager()
        if field_name == "raw_video_file_id":
            sm.update_raw_video_file_id(target, new_file_id)
        elif field_name == "processed_file_id":
            sm.update_processed_file_id(target, new_file_id)
        elif field_name == "wm_clean_file_id" and hasattr(sm, "update_clean_video_file_id"):
            sm.update_clean_video_file_id(target, new_file_id)
    except Exception as exc:
        logger.debug("Session file_id refresh notice (%s): %s", field_name, exc)


_DEFAULT_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "download_video": tool_download_video,
    "schedule_auto_scraper": tool_schedule_auto_scraper,
    "hydrate_from_vault": tool_hydrate_from_vault,
    "detect_and_clean_watermarks": tool_detect_and_clean_watermarks,
    "send_to_telegram_vault": tool_send_to_telegram_vault,
}


_PLANNER_PROMPT_TEMPLATE = """\
You are the Workflow Architect for an autonomous AI video editing system.
Given the USER GOAL, the SECTION NAME, and the current ARTIFACT & PENDING LEDGER,
output ONE JSON execution plan choosing the exact step order and parameter values.

RULES (CRITICAL FOR RPM EFFICIENCY):
1. Return ONE complete section plan in JSON — do NOT expect interactive back-and-forth.
2. You control the order of operations:
   - `run_steps`: steps to execute right now, in exact order, with semantic params (`url`, `title`, `output_title`, `manual_hint`, `account_id`, `schedule_times`, `media_role`).
   - `defer_steps`: steps you intentionally postpone to a later section (`PENDING`), e.g. deferring `send_to_telegram_vault` (`media_role: "raw_video"`) so editing proceeds faster first.
   - `skip_steps`: steps you intentionally skip because `artifacts` already show cached/verified files (e.g. skip `download_video` or `detect_and_clean_watermarks` when `clean_video_path` already exists on retry).
3. If `pending_steps` contains a `PENDING` step whose artifact is now ready and appropriate for this section, include `"resume_pending_ids": ["pend_..."]` or schedule it inside `run_steps`.
4. Available functions:
   - `download_video(url, title, target_platform_hint, force_redownload)`
   - `hydrate_from_vault(identifier, prefer_clean)`
   - `detect_and_clean_watermarks(media_path, output_title, manual_hint, force_reinpaint)`
   - `send_to_telegram_vault(file_path, title, media_role)`  [media_role: "raw_video" | "clean_video" | "master_video"]
   - `schedule_auto_scraper(account_id, schedule_times, target_title, platform)`

SECTION NAME: {section_name}
GOAL: {goal}

CURRENT LEDGER:
{ledger_json}

Return ONLY valid JSON matching:
{{
  "section": "{section_name}",
  "rationale": "<1 concise sentence>",
  "resume_pending_ids": [],
  "run_steps": [
    {{"fn": "<function_name>", "params": {{}}, "reason": "<why now>"}}
  ],
  "defer_steps": [
    {{"fn": "<function_name>", "params": {{}}, "reason": "<why deferred to PENDING>"}}
  ],
  "skip_steps": [
    {{"fn": "<function_name>", "reason": "<why skipped>"}}
  ]
}}
"""


class GeminiWorkflowPlanner:
    """
    Generates a section-by-section execution plan in 1 Gemini call and executes
    the chosen functions sequentially with zero additional RPM burn.
    """

    def __init__(
        self,
        registry: Optional[Dict[str, Callable[..., Dict[str, Any]]]] = None,
        api_key: Optional[str] = None,
    ):
        self.registry: Dict[str, Callable[..., Dict[str, Any]]] = dict(_DEFAULT_REGISTRY)
        if registry:
            self.registry.update(registry)
        self.api_key = api_key

    def plan_section(
        self,
        goal: str,
        ledger: WorkflowLedger,
        section_name: str = "section_1_intake_and_prep",
        gemini_call_fn: Optional[Callable[[str], Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """
        Makes at most 1 Gemini call to design the section workflow order.
        Falls back to a smart artifact-aware default plan if Gemini is unavailable.
        """
        prompt = _PLANNER_PROMPT_TEMPLATE.format(
            section_name=section_name,
            goal=goal,
            ledger_json=json.dumps(ledger.summary_for_llm(), indent=2),
        )

        raw_text: Optional[str] = None
        if gemini_call_fn is not None:
            raw_text = gemini_call_fn(prompt)
        elif _HAS_ROUTER and gemini_router is not None:
            try:
                raw_text = gemini_router.generate(
                    task_type="reasoning",
                    prompt=prompt,
                    module_name="workflow_planner",
                    gen_config={"temperature": 0.1},
                    api_key=self.api_key,
                )
            except Exception as exc:
                logger.warning("⚠️ [WORKFLOW PLANNER] Gemini call failed (%s); using artifact-aware fallback.", exc)

        parsed = _extract_json_block(raw_text) if raw_text else None
        if isinstance(parsed, dict) and isinstance(parsed.get("run_steps"), list):
            return parsed

        return self._fallback_section_plan(goal=goal, ledger=ledger, section_name=section_name)

    def _fallback_section_plan(
        self,
        goal: str,
        ledger: WorkflowLedger,
        section_name: str,
    ) -> Dict[str, Any]:
        run_steps: List[Dict[str, Any]] = []
        skip_steps: List[Dict[str, Any]] = []
        defer_steps: List[Dict[str, Any]] = []

        url = ledger.artifacts.get("url")
        raw_p = ledger.artifacts.get("raw_video_path")
        clean_p = ledger.artifacts.get("clean_video_path")
        title = ledger.artifacts.get("title")

        if clean_p and os.path.isfile(clean_p):
            skip_steps.append({"fn": "download_video", "reason": "clean_video already exists on disk"})
            skip_steps.append({"fn": "detect_and_clean_watermarks", "reason": "clean_video already cached"})
        else:
            if not raw_p or not os.path.isfile(raw_p):
                if url:
                    run_steps.append({
                        "fn": "download_video",
                        "params": {"url": url, "title": title},
                        "reason": "Raw video missing locally; downloading URL.",
                    })
                else:
                    run_steps.append({
                        "fn": "hydrate_from_vault",
                        "params": {"identifier": ledger.clip_id, "prefer_clean": True},
                        "reason": "Hydrate cached clean/raw video from Telegram Vault.",
                    })
            else:
                skip_steps.append({"fn": "download_video", "reason": "raw_video already present"})

            run_steps.append({
                "fn": "detect_and_clean_watermarks",
                "params": {"output_title": title},
                "reason": "Detect and clean watermarks upfront.",
            })

        return {
            "section": section_name,
            "rationale": f"Deterministic artifact-aware plan for {section_name}: {goal[:80]}",
            "resume_pending_ids": [],
            "run_steps": run_steps,
            "defer_steps": defer_steps,
            "skip_steps": skip_steps,
        }

    def execute_section_plan(
        self,
        plan: Dict[str, Any],
        ledger: WorkflowLedger,
        session_manager=None,
    ) -> Dict[str, Any]:
        """
        Executes Gemini's ordered `run_steps` + `resume_pending_ids`, records
        `defer_steps` into `ledger.pending_steps`, and logs `skip_steps`.
        """
        executed: List[Dict[str, Any]] = []

        # 1. Queue newly deferred steps as PENDING
        for d_step in plan.get("defer_steps") or []:
            if not isinstance(d_step, dict) or not d_step.get("fn"):
                continue
            pend = ledger.add_pending(
                fn=str(d_step["fn"]),
                params=d_step.get("params") or {},
                reason=str(d_step.get("reason") or "Deferred by Gemini workflow plan"),
            )
            logger.info("⏸️ [DEFERRED PENDING] %s (%s): %s", pend["fn"], pend["step_id"], pend["reason"])

        # 2. Record explicitly skipped steps
        for s_step in plan.get("skip_steps") or []:
            if isinstance(s_step, dict) and s_step.get("fn"):
                ledger.skipped_steps.append(s_step)
                logger.info("⏭️ [SKIPPED STEP] %s: %s", s_step.get("fn"), s_step.get("reason", ""))

        # 3. Resume any explicitly requested PENDING steps first
        resume_ids = set(plan.get("resume_pending_ids") or [])
        if resume_ids:
            for pend in list(ledger.get_pending()):
                if pend.get("step_id") in resume_ids:
                    res = self._invoke_tool(pend["fn"], pend.get("params") or {}, ledger)
                    ledger.mark_pending_completed(pend["step_id"], res)
                    executed.append({"fn": pend["fn"], "resumed_from": pend["step_id"], "result": res})

        # 4. Run ordered section steps sequentially
        for step in plan.get("run_steps") or []:
            if not isinstance(step, dict):
                continue
            fn_name = str(step.get("fn") or "").strip()
            params = step.get("params") if isinstance(step.get("params"), dict) else {}
            if not fn_name:
                continue

            res = self._invoke_tool(fn_name, params, ledger)
            record = {"fn": fn_name, "params": params, "result": res, "ts": time.time()}
            ledger.completed_steps.append(record)
            executed.append(record)

            # If this step also satisfies an existing PENDING entry for the same fn, mark it completed
            if res.get("ok"):
                target_role = params.get("media_role")
                for pend in list(ledger.get_pending(fn_filter=fn_name)):
                    if not target_role or pend.get("params", {}).get("media_role") == target_role:
                        ledger.mark_pending_completed(pend["step_id"], res)

        ledger.sync_to_session(session_manager=session_manager)
        return {
            "section": plan.get("section"),
            "executed": executed,
            "pending": ledger.get_pending(),
            "artifacts": dict(ledger.artifacts),
        }

    def flush_pending_vault_steps(
        self,
        ledger: WorkflowLedger,
        session_manager=None,
    ) -> List[Dict[str, Any]]:
        """
        Programmatic safety flush before cleanup/exit: ensures any deferred
        `send_to_telegram_vault` step pointing to an existing local file is
        persisted so ephemeral GitHub Actions runners never lose work.
        """
        flushed: List[Dict[str, Any]] = []
        for pend in list(ledger.get_pending(fn_filter="send_to_telegram_vault")):
            res = self._invoke_tool("send_to_telegram_vault", pend.get("params") or {}, ledger)
            ledger.mark_pending_completed(pend["step_id"], res)
            flushed.append({"step_id": pend["step_id"], "result": res})
        if flushed:
            ledger.sync_to_session(session_manager=session_manager)
        return flushed

    def _invoke_tool(
        self,
        fn_name: str,
        params: Dict[str, Any],
        ledger: WorkflowLedger,
    ) -> Dict[str, Any]:
        fn = self.registry.get(fn_name)
        if fn is None:
            logger.warning("⚠️ [WORKFLOW PLANNER] Unknown function requested by plan: '%s'", fn_name)
            return {"ok": False, "error": f"Unknown tool function: {fn_name}"}
        try:
            return fn(ledger, **params)
        except TypeError as arg_err:
            # Tolerate minor parameter name mismatches by filtering to accepted kwargs
            import inspect
            sig = inspect.signature(fn)
            filtered = {k: v for k, v in params.items() if k in sig.parameters}
            if filtered != params:
                try:
                    return fn(ledger, **filtered)
                except Exception as inner_err:
                    return {"ok": False, "error": f"Execution error in {fn_name}: {inner_err}"}
            return {"ok": False, "error": f"Invalid arguments for {fn_name}: {arg_err}"}
        except Exception as exc:
            logger.warning("⚠️ [WORKFLOW PLANNER] Tool '%s' failed: %s", fn_name, exc)
            return {"ok": False, "error": str(exc)}
