"""
Telegram_Storage_Modules / telegram_session_manager.py
========================================================================
Tracks reel review sessions, message IDs, approval states, and custom titles.
Saves session state persistently to `data/telegram_sessions.json` and syncs to Storage Group.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Tuple

logger = logging.getLogger("telegram_session_manager")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_REPO_ROOT, "data")
SESSIONS_FILE = os.path.join(DATA_DIR, "telegram_sessions.json")


class TelegramSessionManager:
    """
    Manages persistent Telegram approval sessions and title capture states.
    """
    _last_vault_sync_time: float = 0.0
    _VAULT_SYNC_DEBOUNCE_SEC: float = 20.0

    def __init__(self, sessions_file: str = SESSIONS_FILE):
        self.sessions_file = sessions_file
        self._last_disk_mtime: float = 0.0
        os.makedirs(os.path.dirname(self.sessions_file), exist_ok=True)
        self.sessions: Dict[str, Dict[str, Any]] = self._load_sessions()
        if self._cleanup_stale_awaiting_title():
            self._save_sessions()
        if os.path.exists(self.sessions_file):
            try:
                self._last_disk_mtime = os.path.getmtime(self.sessions_file)
            except Exception:
                pass

    def _cleanup_stale_awaiting_title(self, max_age_seconds: float = 1800.0) -> bool:
        """Auto-reverts any session that has been in AWAITING_TITLE for longer than max_age_seconds or missing chat_id."""
        now = time.time()
        modified = False
        for sid, s in self.sessions.items():
            if s.get("status") == "AWAITING_TITLE":
                up_at = s.get("updated_at") or s.get("created_at") or 0
                req_chat = s.get("requestor_chat_id")
                if (now - up_at) > max_age_seconds or not req_chat:
                    s["status"] = "AWAITING_REVIEW"
                    s["updated_at"] = now
                    modified = True
                    logger.info("↩️ [SESSION TIMEOUT] Auto-reverted stale/orphaned AWAITING_TITLE session %s back to AWAITING_REVIEW.", sid)
        return modified

    def _load_sessions(self) -> Dict[str, Dict[str, Any]]:
        if os.path.exists(self.sessions_file):
            try:
                with open(self.sessions_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"⚠️ Could not load telegram sessions file: {e}")
        return {}

    def _refresh_from_disk(self):
        """Refreshes internal session state from disk if modified by another instance or thread."""
        if os.path.exists(self.sessions_file):
            try:
                mtime = os.path.getmtime(self.sessions_file)
                if mtime > self._last_disk_mtime:
                    disk_sessions = self._load_sessions()
                    for sid, sdata in disk_sessions.items():
                        if sid not in self.sessions:
                            self.sessions[sid] = sdata
                        else:
                            cur = self.sessions[sid]
                            if sdata.get("updated_at", 0) >= cur.get("updated_at", 0):
                                for k, v in sdata.items():
                                    if v is not None or cur.get(k) is None:
                                        cur[k] = v
                    self._last_disk_mtime = mtime
                    self._cleanup_stale_awaiting_title()
            except Exception as e:
                logger.debug("Notice refreshing sessions from disk: %s", e)

    def _save_sessions(self, force_vault_sync: bool = False):
        try:
            self._refresh_from_disk()
            with open(self.sessions_file, "w", encoding="utf-8") as f:
                json.dump(self.sessions, f, indent=2, ensure_ascii=False)
            if os.path.exists(self.sessions_file):
                try:
                    self._last_disk_mtime = os.path.getmtime(self.sessions_file)
                except Exception:
                    pass
            
            # Automatic sync to Telegram Storage Group Vault (debounced: max once per 20s to prevent pin flood 429)
            try:
                now = time.time()
                if force_vault_sync or (now - TelegramSessionManager._last_vault_sync_time) >= self._VAULT_SYNC_DEBOUNCE_SEC:
                    from Telegram_Storage_Modules.telegram_user_manager import _upload_file_to_telegram_storage
                    from Telegram_Storage_Modules.telegram_vault_indexer import TelegramVaultIndexer
                    storage_group_id = os.getenv("TELEGRAM_STORAGE_GROUP_ID")
                    if storage_group_id and os.path.exists(self.sessions_file):
                        caption = f"📝 **[VAULT BACKUP]** `telegram_sessions.json` (Updated {time.strftime('%H:%M:%S')})"
                        ts_doc_id = _upload_file_to_telegram_storage(self.sessions_file, caption=caption)
                        if ts_doc_id:
                            TelegramSessionManager._last_vault_sync_time = now
                            indexer = TelegramVaultIndexer()
                            indexer.vault_index["telegram_sessions_file_id"] = ts_doc_id
                            indexer._save_local_index()
                            indexer.upload_and_pin_vault_index_sync(force=force_vault_sync)
                            logger.info("✅ [SESSION VAULT BACKUP] Uploaded & PINNED updated telegram_sessions.json to Storage Group (file_id: %s)", ts_doc_id[:15])
            except Exception as _ts_err:
                logger.debug("Notice uploading telegram_sessions.json to vault: %s", _ts_err)
        except Exception as e:
            logger.error(f"❌ Failed to save telegram sessions file: {e}")

    def create_session(
        self,
        video_path: str,
        creator: str = "General",
        clip_id: Optional[str] = None,
        raw_video_path: Optional[str] = None,
        clean_video_path: Optional[str] = None,
        requestor_chat_id: Optional[int] = None,
        selected_audio: Optional[str] = None,
        raw_video_file_id: Optional[str] = None,
        wm_clean_file_id: Optional[str] = None,
        social_url: Optional[str] = None,
        processed_file_id: Optional[str] = None,
        seo_result: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Creates a new review session for a rendered video reel.
        Robustly resolves clip_id, raw_video_path, clean_video_path, selected_audio, and file_ids.
        """
        bname = os.path.basename(video_path)
        if not clip_id or clip_id == "Processed Shorts":
            if "_master.mp4" in bname:
                clip_id = bname.replace("_master.mp4", "")
            else:
                clip_id = os.path.basename(os.path.dirname(video_path))

        if not raw_video_path and clip_id:
            clean_cid = clip_id.replace("manual_", "").strip()
            for cand_path in [
                os.path.join(_REPO_ROOT, "downloads", clip_id, "video.mp4"),
                os.path.join(_REPO_ROOT, "downloads", clean_cid, "video.mp4"),
                os.path.join(_REPO_ROOT, "downloads", f"manual_{clean_cid}", "video.mp4"),
            ]:
                if os.path.exists(cand_path) and os.path.getsize(cand_path) > 1024:
                    raw_video_path = cand_path
                    break

        if not clean_video_path and clip_id:
            clean_cid = clip_id.replace("manual_", "").replace("auto_", "").strip()
            for cand_clean in [
                os.path.join(_REPO_ROOT, "downloads", clip_id, f"manual_clean_{clean_cid}.mp4"),
                os.path.join(_REPO_ROOT, "downloads", clip_id, f"auto_clean_{clean_cid}.mp4"),
                os.path.join(_REPO_ROOT, "downloads", clip_id, "video_inpainted_clean.mp4"),
                os.path.join(_REPO_ROOT, "downloads", f"manual_{clean_cid}", f"manual_clean_{clean_cid}.mp4"),
                os.path.join(_REPO_ROOT, "downloads", f"auto_{clean_cid}", f"auto_clean_{clean_cid}.mp4"),
            ]:
                if os.path.exists(cand_clean) and os.path.getsize(cand_clean) > 1024:
                    clean_video_path = cand_clean
                    break

        if (not raw_video_file_id or not wm_clean_file_id) and clip_id:
            try:
                from Telegram_Storage_Modules.telegram_vault_indexer import TelegramVaultIndexer
                vi = TelegramVaultIndexer()
                clean_cid = clip_id.replace("manual_", "").replace("auto_", "").strip()
                entry = vi.find_entry_by_shortcode(clean_cid) or vi.find_entry_by_shortcode(clip_id)
                if entry:
                    if not raw_video_file_id:
                        raw_video_file_id = (
                            entry.get("media_file_ids", {}).get("raw_video_file_id") or
                            entry.get("raw_video_file_id") or
                            entry.get("raw_file_id")
                        )
                    if not wm_clean_file_id:
                        wm_clean_file_id = (
                            entry.get("media_file_ids", {}).get("wm_clean_file_id") or
                            entry.get("wm_clean_file_id")
                        )
            except Exception:
                pass

        if not selected_audio and clip_id:
            try:
                from Gemini_Modules.clip_intelligence_store import ClipIntelligenceStore
                c_intel = ClipIntelligenceStore().load(clip_id)
                if c_intel:
                    a_data = c_intel.get("audio_data", {})
                    selected_audio = (
                        a_data.get("selected_bgm_track")
                        or a_data.get("selected_audio_track")
                        or c_intel.get("selected_audio")
                    )
            except Exception:
                pass

        sess_id = f"sess_{int(time.time())}_{abs(hash(video_path)) % 10000}"
        session_data = {
            "session_id": sess_id,
            "telegram_message_id": None,
            "requestor_chat_id": requestor_chat_id,
            "video_path": os.path.abspath(video_path),
            "raw_video_path": os.path.abspath(raw_video_path) if raw_video_path and os.path.exists(raw_video_path) else None,
            "clean_video_path": os.path.abspath(clean_video_path) if clean_video_path and os.path.exists(clean_video_path) else None,
            "clean_raw_path": os.path.abspath(clean_video_path) if clean_video_path and os.path.exists(clean_video_path) else None,
            "raw_video_file_id": raw_video_file_id,
            "wm_clean_file_id": wm_clean_file_id,
            "processed_file_id": processed_file_id,
            "master_file_id": processed_file_id,
            "social_url": social_url,
            "clip_id": clip_id,
            "creator": creator,
            "status": "AWAITING_REVIEW",
            "selected_audio": selected_audio,
            "custom_title": None,
            "seo_result": seo_result or {},
            "created_at": time.time(),
            "updated_at": time.time()
        }
        self.sessions[sess_id] = session_data
        logger.info(f"📝 [SESSION CREATED] {sess_id} for clip '{clip_id}' (raw_file_id={bool(raw_video_file_id)}, processed_file_id={bool(processed_file_id)}, social_url={social_url})")
        self._save_sessions()
        logger.info(f"📝 Created Telegram review session: {sess_id} for '{os.path.basename(video_path)}' (clip_id='{clip_id}', selected_audio='{selected_audio}')")
        return sess_id

    def update_raw_video_file_id(self, session_id_or_clip_id: str, raw_file_id: str):
        """Links raw_video_file_id to active session. Skips save if file_id is unchanged (prevents Telegram 429)."""
        if not raw_file_id:
            return
        sess = self.get_session(session_id_or_clip_id)
        if sess:
            if sess.get("raw_video_file_id") == raw_file_id:
                logger.debug(f"[SESSION] raw_video_file_id unchanged for {sess.get('session_id')} — skipping redundant cloud save.")
                return
            sess["raw_video_file_id"] = raw_file_id
            sess["updated_at"] = time.time()
            self._save_sessions()
            logger.info(f"💾 [SESSION] Linked raw_video_file_id to session {sess.get('session_id')}")

    def update_processed_file_id(self, session_id_or_clip_id: str, processed_file_id: str):
        """Links rendered master reel processed_file_id to active session. Skips save if file_id is unchanged."""
        if not processed_file_id:
            return
        sess = self.get_session(session_id_or_clip_id)
        if sess:
            if sess.get("processed_file_id") == processed_file_id and sess.get("master_file_id") == processed_file_id:
                logger.debug(f"[SESSION] processed_file_id unchanged for {sess.get('session_id')} — skipping redundant save.")
                return
            sess["processed_file_id"] = processed_file_id
            sess["master_file_id"] = processed_file_id
            sess["updated_at"] = time.time()
            self._save_sessions()
            logger.info(f"💾 [SESSION] Linked processed_file_id to session {sess.get('session_id')}")

    def update_clean_video_file_id(self, session_id_or_clip_id: str, wm_clean_file_id: str):
        """Links/refreshes wm_clean_file_id on active session. Skips save if unchanged."""
        if not wm_clean_file_id:
            return
        sess = self.get_session(session_id_or_clip_id)
        if sess:
            if sess.get("wm_clean_file_id") == wm_clean_file_id:
                logger.debug(f"[SESSION] wm_clean_file_id unchanged for {sess.get('session_id')} — skipping redundant save.")
                return
            sess["wm_clean_file_id"] = wm_clean_file_id
            sess["updated_at"] = time.time()
            self._save_sessions()
            logger.info(f"💾 [SESSION] Refreshed wm_clean_file_id on session {sess.get('session_id')}")

    def update_workflow_state(
        self,
        session_id_or_clip_id: str,
        artifacts: Optional[Dict[str, Any]] = None,
        pending_steps: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """Stores workflow artifact paths/IDs and deferred PENDING steps on the active session."""
        sess = self.get_session(session_id_or_clip_id)
        if not sess:
            return False
        if artifacts is not None:
            sess["workflow_artifacts"] = dict(artifacts)
            if artifacts.get("raw_video_file_id"):
                sess["raw_video_file_id"] = artifacts["raw_video_file_id"]
            if artifacts.get("wm_clean_file_id"):
                sess["wm_clean_file_id"] = artifacts["wm_clean_file_id"]
            if artifacts.get("processed_file_id"):
                sess["processed_file_id"] = artifacts["processed_file_id"]
                sess["master_file_id"] = artifacts["processed_file_id"]
        if pending_steps is not None:
            sess["pending_steps"] = list(pending_steps)
        sess["updated_at"] = time.time()
        self._save_sessions()
        return True


    def update_message_id(self, session_id: str, message_id: int):
        """Links Telegram message ID to session."""
        if session_id in self.sessions:
            self.sessions[session_id]["telegram_message_id"] = message_id
            self.sessions[session_id]["updated_at"] = time.time()
            self._save_sessions()

    def set_awaiting_title(self, session_id: str) -> bool:
        """Marks session as awaiting custom title from user."""
        if session_id in self.sessions:
            self.sessions[session_id]["status"] = "AWAITING_TITLE"
            self.sessions[session_id]["updated_at"] = time.time()
            self._save_sessions()
            return True
        return False

    def revert_awaiting_title(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Reverts session status from AWAITING_TITLE back to AWAITING_REVIEW."""
        if session_id in self.sessions:
            self.sessions[session_id]["status"] = "AWAITING_REVIEW"
            self.sessions[session_id]["updated_at"] = time.time()
            self._save_sessions()
            logger.info(f"↩️ Session {session_id} reverted from AWAITING_TITLE back to AWAITING_REVIEW.")
            return self.sessions[session_id]
        return None

    def set_approved_title(self, session_id: str, custom_title: str) -> Optional[Dict[str, Any]]:
        """Sets custom title, marks session APPROVED, and returns session data."""
        if session_id in self.sessions:
            self.sessions[session_id]["custom_title"] = custom_title
            self.sessions[session_id]["status"] = "APPROVED"
            self.sessions[session_id]["updated_at"] = time.time()
            self._save_sessions()
            logger.info(f"✅ Session {session_id} approved with title: '{custom_title}'")
            return self.sessions[session_id]
        return None

    def set_seo_result(self, session_id: str, seo_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Stores pre-generated multi-platform SEO results in the session."""
        self._refresh_from_disk()
        sess = self.get_session(session_id)
        if sess and isinstance(seo_result, dict):
            sid = sess.get("session_id", session_id)
            if sid in self.sessions:
                self.sessions[sid]["seo_result"] = seo_result
                self.sessions[sid]["updated_at"] = time.time()
                self._save_sessions()
                logger.info(f"📊 Session {sid} updated with generated SEO metadata.")
                return self.sessions[sid]
        return sess

    def set_rejected(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Marks session REJECTED and returns session data."""
        self._refresh_from_disk()
        sid = str(session_id).strip()
        target_s = self.sessions.get(sid)
        if not target_s:
            # Fallback search by clip_id or matching session
            target_s = self.get_session(sid)
            if target_s and target_s.get("session_id"):
                sid = target_s["session_id"]

        if target_s and sid in self.sessions:
            self.sessions[sid]["status"] = "REJECTED"
            self.sessions[sid]["updated_at"] = time.time()
            self._save_sessions()
            logger.info(f"🗑️ Session {sid} marked REJECTED.")
            return self.sessions[sid]
        return target_s

    def record_rendered_attempt(self, chat_id_or_sess_id: Any, video_path: str, clip_id: Optional[str] = None):
        """Records rendered attempt path into active session attempt history matching the specific clip."""
        str_key = str(chat_id_or_sess_id)
        target_sess = None
        if str_key in self.sessions:
            target_sess = self.sessions[str_key]
        else:
            cid = clip_id or os.path.basename(video_path).replace("_master.mp4", "")
            clean_cid = cid.replace("manual_", "").replace("auto_", "").strip()
            matching = [s for s in self.sessions.values() if str(s.get("requestor_chat_id")) == str_key]
            # Only match sessions belonging to this clip to prevent cross-session contamination
            clip_matching = [
                s for s in matching
                if s.get("clip_id") in (cid, f"manual_{clean_cid}", clean_cid)
                or (s.get("video_path") and (clean_cid in s.get("video_path") or cid in s.get("video_path")))
            ]
            if clip_matching:
                clip_matching.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
                target_sess = clip_matching[0]

        if target_sess:
            history = target_sess.setdefault("attempt_history", [])
            if video_path not in history:
                history.append(video_path)
            target_sess["updated_at"] = time.time()
            self._save_sessions()

    def register_retry(self, chat_id_or_user_id: Any) -> Tuple[bool, int]:
        """Registers a retry attempt for the active session. Returns (should_retry, new_count)."""
        str_key = str(chat_id_or_user_id)
        target_sess = None
        if str_key in self.sessions:
            target_sess = self.sessions[str_key]
        else:
            matching = [s for s in self.sessions.values() if str(s.get("requestor_chat_id")) == str_key]
            if matching:
                matching.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
                target_sess = matching[0]

        if target_sess:
            count = target_sess.get("retry_count", 0) + 1
            target_sess["retry_count"] = count
            target_sess["updated_at"] = time.time()
            self._save_sessions()
            from Core_Modules import MAX_RETRIES
            return (count <= MAX_RETRIES, count)

        return (True, 1)

    def get_pending_title_session(self, chat_id: Optional[Any] = None, max_age_seconds: float = 1800.0) -> Optional[Dict[str, Any]]:
        """
        Returns the active session waiting for a custom title for the specified chat_id.
        CRITICAL RULES:
          1. If chat_id is specified, ONLY return a session belonging to that exact chat_id.
             NEVER fall back to another user's or an orphaned session.
          2. Auto-reverts any session that has been in AWAITING_TITLE for longer than max_age_seconds
             (default 30 mins) or that lacks a valid requestor_chat_id back to AWAITING_REVIEW.
        """
        self._refresh_from_disk()
        if self._cleanup_stale_awaiting_title(max_age_seconds=max_age_seconds):
            self._save_sessions()

        awaiting = [
            s for s in self.sessions.values()
            if s.get("status") == "AWAITING_TITLE"
        ]
        if not awaiting:
            return None

        awaiting.sort(key=lambda x: x.get("updated_at", 0), reverse=True)

        if chat_id is not None:
            chat_str = str(chat_id).strip()
            for s in awaiting:
                req_id = str(s.get("requestor_chat_id", "")).strip()
                if req_id and req_id == chat_str:
                    return s
            # STRICT: If chat_id is specified and no session belongs to this user, return None!
            return None

        return awaiting[0]

    def get_session(self, session_id_or_clip_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves session by session_id, or by matching clip_id (most recent active session first)."""
        if not session_id_or_clip_id:
            return None
        self._refresh_from_disk()
        sid = str(session_id_or_clip_id).strip()
        if sid in self.sessions:
            return self.sessions[sid]

        sid_clean = sid.replace("manual_", "").strip()
        matches = []
        for s in self.sessions.values():
            c_id = str(s.get("clip_id", "")).strip()
            c_clean = c_id.replace("manual_", "").strip()
            if sid == c_id or (sid_clean and sid_clean == c_clean):
                matches.append((3, s))
            elif sid in c_id or (c_clean and c_clean in sid):
                matches.append((2, s))

        if matches:
            matches.sort(
                key=lambda item: (
                    item[0],
                    bool(item[1].get("raw_video_file_id") or (item[1].get("raw_video_path") and os.path.exists(item[1]["raw_video_path"]))),
                    item[1].get("status") != "REJECTED",
                    item[1].get("updated_at", 0)
                ),
                reverse=True
            )
            return matches[0][1]
        return None


# Global singleton instance
session_manager = TelegramSessionManager()
