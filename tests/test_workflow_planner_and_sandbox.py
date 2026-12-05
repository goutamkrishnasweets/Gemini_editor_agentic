import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from Gemini_Modules.python_calc_sandbox import (
    PythonCalcSandbox,
    compute_xfade_offsets,
    ensure_even_dims,
)
from Gemini_Modules.workflow_planner import (
    GeminiWorkflowPlanner,
    WorkflowLedger,
)
from Gemini_Modules.gemini_director import GeminiDirector


def test_even_dims_and_xfade_math():
    assert ensure_even_dims(1081, 1921) == (1080, 1920)
    assert ensure_even_dims(1080, 1920) == (1080, 1920)
    assert ensure_even_dims(1, 1) == (2, 2)

    # 3 clips: [3.0s, 4.0s, 2.5s] with transitions [0.5s, 0.4s]
    # offset[0] = 3.0 - 0.5 = 2.5
    # offset[1] = 2.5 + 4.0 - 0.4 = 6.1
    offsets = compute_xfade_offsets([3.0, 4.0, 2.5], [0.5, 0.4])
    assert offsets == [2.5, 6.1]


def test_sandbox_strips_secrets_and_creates_motion_asset(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_GEMINI_123")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET_TG_456")
    monkeypatch.setenv("GH_PAT", "SECRET_GH_789")

    sandbox = PythonCalcSandbox(timeout_seconds=15)
    script = """
import json, os
from PIL import Image, ImageDraw

leaked = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "GH_PAT")}
img = Image.new("RGBA", (320, 120), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)
draw.rectangle([10, 10, 310, 110], fill=(255, 40, 80, 220))
out_png = os.path.join(os.environ["AMTCE_WORK_DIR"], "badge.png")
img.save(out_png)
offsets = compute_xfade_offsets([2.5, 3.0], [0.5])
print(json.dumps({"leaked": leaked, "offsets": offsets}))
"""
    res = sandbox.run_script(script, work_dir=str(tmp_path), context_vars={"clip_id": "test_1"})
    assert res["ok"], f"Sandbox failed: {res['stderr']}"
    payload = json.loads(res["stdout"].strip())
    assert payload["leaked"] == {"GEMINI_API_KEY": None, "TELEGRAM_BOT_TOKEN": None, "GH_PAT": None}
    assert payload["offsets"] == [2.0]
    assert any(p.endswith("badge.png") and os.path.isfile(p) for p in res["created_files"])


def test_sandbox_enforces_timeout(tmp_path):
    sandbox = PythonCalcSandbox(timeout_seconds=3)
    res = sandbox.run_script("import time\ntime.sleep(10)\n", work_dir=str(tmp_path))
    assert not res["ok"]
    assert res["returncode"] == -9
    assert "timed out" in res["stderr"].lower()


def test_workflow_planner_single_call_defers_and_resumes_pending(tmp_path):
    raw_file = tmp_path / "raw.mp4"
    raw_file.write_bytes(b"\x00" * 2048)
    clean_file = tmp_path / "Luxury_Watch_clean.mp4"

    vault_calls = []

    def fake_download(ledger, url, title=None, **kwargs):
        ledger.artifacts["url"] = url
        ledger.artifacts["title"] = title
        ledger.artifacts["raw_video_path"] = str(raw_file)
        return {"ok": True, "video_path": str(raw_file)}

    def fake_watermark(ledger, output_title=None, manual_hint=None, **kwargs):
        clean_file.write_bytes(b"\x01" * 2048)
        ledger.artifacts["clean_video_path"] = str(clean_file)
        return {"ok": True, "clean_video_path": str(clean_file), "hint_used": manual_hint}

    def fake_vault(ledger, file_path=None, title=None, media_role="clean_video", **kwargs):
        vault_calls.append({"role": media_role, "title": title})
        return {"ok": True, "media_role": media_role, "file_id": f"fid_{media_role}_{len(vault_calls)}"}

    planner = GeminiWorkflowPlanner(
        registry={
            "download_video": fake_download,
            "detect_and_clean_watermarks": fake_watermark,
            "send_to_telegram_vault": fake_vault,
        }
    )

    ledger = WorkflowLedger(clip_id="clip_xyz", requestor_chat_id="999", clip_dir=str(tmp_path))
    gemini_calls = []

    def mock_gemini_section1(prompt: str) -> str:
        gemini_calls.append(prompt)
        return json.dumps({
            "section": "section_1_intake_and_prep",
            "rationale": "Download and clean first; defer raw vault upload to stay fast.",
            "run_steps": [
                {"fn": "download_video", "params": {"url": "https://example.com/reel/abc", "title": "Luxury Watch"}},
                {"fn": "detect_and_clean_watermarks", "params": {"output_title": "Luxury Watch", "manual_hint": "corner logo"}},
            ],
            "defer_steps": [
                {"fn": "send_to_telegram_vault", "params": {"media_role": "raw_video", "title": "Luxury Watch"}, "reason": "Upload raw later"}
            ],
            "skip_steps": [],
        })

    plan1 = planner.plan_section(goal="Process luxury watch reel", ledger=ledger, gemini_call_fn=mock_gemini_section1)
    exec1 = planner.execute_section_plan(plan1, ledger)

    # Strictly 1 Gemini call for Section 1, zero vault upload yet (deferred as PENDING)
    assert len(gemini_calls) == 1
    assert len(exec1["executed"]) == 2
    assert len(vault_calls) == 0
    assert len(ledger.get_pending("send_to_telegram_vault")) == 1
    pend_id = ledger.get_pending("send_to_telegram_vault")[0]["step_id"]

    # Now flush pending vault step later (or resume by pending ID in a later section)
    flushed = planner.flush_pending_vault_steps(ledger)
    assert len(flushed) == 1
    assert flushed[0]["step_id"] == pend_id
    assert flushed[0]["result"]["file_id"] == "fid_raw_video_1"
    assert ledger.get_pending("send_to_telegram_vault") == []


def test_workflow_planner_fallback_skips_when_clean_cached(tmp_path):
    clean_file = tmp_path / "cached_clean.mp4"
    clean_file.write_bytes(b"\x02" * 4096)

    ledger = WorkflowLedger(clip_id="cached_clip", clip_dir=str(tmp_path))
    ledger.artifacts["clean_video_path"] = str(clean_file)

    planner = GeminiWorkflowPlanner()
    plan = planner.plan_section(
        goal="Re-edit reel",
        ledger=ledger,
        gemini_call_fn=lambda _p: None,  # Simulate API offline -> deterministic cache-aware fallback
    )
    assert plan["run_steps"] == []
    skipped_names = {s["fn"] for s in plan["skip_steps"]}
    assert "download_video" in skipped_names
    assert "detect_and_clean_watermarks" in skipped_names


def test_director_sandbox_and_ffmpeg_self_heal(tmp_path):
    src_video = tmp_path / "clean.mp4"
    src_video.write_bytes(b"\x00" * 4096)
    out_video = tmp_path / "out_master.mp4"

    director = GeminiDirector(sandbox_timeout=15)
    gemini_prompts = []

    def fake_gemini(prompt: str) -> str:
        gemini_prompts.append(prompt)
        if len(gemini_prompts) == 1:
            return json.dumps({
                "creative_concept": "Kinetic badge overlay + crisp grade",
                "prep_python_script": (
                    "import os\n"
                    "from PIL import Image\n"
                    "p = os.path.join(os.environ['AMTCE_WORK_DIR'], 'title_card.png')\n"
                    "Image.new('RGBA', (200, 80), (10, 20, 30, 200)).save(p)\n"
                    "print('{\"card\": \"title_card.png\"}')\n"
                ),
                "await_calc_before_ffmpeg": False,
                "extra_input_paths": ["title_card.png"],
                "filter_complex": "[0:v]scale=1080:1920[bg];[bg][1:v]overlay=20:20,bad_typo_filter[vout]",
                "map_video": "[vout]",
            })
        # Self-heal retry after FFmpeg stderr failure
        return json.dumps({
            "extra_input_paths": ["title_card.png"],
            "filter_complex": "[0:v]scale=1080:1920[bg];[bg][1:v]overlay=20:20[vout]",
            "map_video": "[vout]",
        })

    ffmpeg_calls = []

    def fake_ffmpeg(cmd):
        ffmpeg_calls.append(cmd)
        if len(ffmpeg_calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No such filter: 'bad_typo_filter'")
        out_video.write_bytes(b"\x03" * 4096)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("Gemini_Modules.gemini_director.probe_media") as mock_probe, \
         patch("Gemini_Modules.gemini_director.detect_scene_cuts_cv", return_value={"cuts_s": [0.0, 2.5], "duration_s": 5.0}), \
         patch("Gemini_Modules.gemini_director.probe_audio_beats", return_value={"bpm": 120.0, "beats_s": [0.5, 1.0], "drops_s": []}):
        mock_probe.side_effect = lambda p: {
            "exists": True,
            "path": p,
            "width": 1080,
            "height": 1920,
            "fps": 30.0,
            "duration": 5.0,
            "has_audio": False,
        }
        res = director.direct_and_render(
            video_path=str(src_video),
            output_path=str(out_video),
            gemini_call_fn=fake_gemini,
            ffmpeg_runner_fn=fake_ffmpeg,
        )

    assert res["status"] == "EXECUTED"
    assert res["self_healed"] is True
    assert len(gemini_prompts) == 2
    assert "bad_typo_filter" in gemini_prompts[1]
    assert res["sandbox_result"]["ok"] is True
    assert any(p.endswith("title_card.png") for p in res["sandbox_result"]["created_files"])


def test_step06_uses_gemini_director_as_primary_by_default(tmp_path, monkeypatch):
    import importlib
    step06 = importlib.import_module("Phase_2.06_ffmpeg_synthesis")
    monkeypatch.delenv("ENABLE_GEMINI_DIRECTOR", raising=False)
    monkeypatch.delenv("DISABLE_GEMINI_DIRECTOR", raising=False)

    src_video = tmp_path / "clean.mp4"
    src_video.write_bytes(b"\x00" * 2048)
    out_video = tmp_path / "master.mp4"

    def _fake_render(self, **kwargs):
        out_video.write_bytes(b"\x04" * 2048)
        return {"status": "EXECUTED", "creative_concept": "Primary path", "output_path": str(out_video)}

    with patch("Gemini_Modules.gemini_director.GeminiDirector.direct_and_render", side_effect=_fake_render, autospec=True) as mock_dir, \
         patch("Gemini_Modules.gemini_ffmpeg_synthesis.GeminiFFmpegEngine.run_full_pipeline") as mock_legacy:
        res = step06.synthesize_editing_plan(
            video_path=str(src_video),
            output_path=str(out_video),
            target_duration=15.0,
        )

    assert res["status"] == "EXECUTED"
    assert mock_dir.called
    assert not mock_legacy.called
