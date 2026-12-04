"""Provider selection/key regressions. All config writes use temporary files.

No real API requests, keys, audio devices or engine/model initialization.
Qt widgets are exercised on the test process's main thread, offscreen.
"""
import ast
import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from memory import config_manager as cm
from providers import registry
from providers.llm_openai import PRESETS, resolve_config

ROOT = Path(__file__).resolve().parents[1]
GEMINI = "openai_compat@gemini"


def fixture(mode="gemini"):
    return {
        "gemini_api_key": "test-only-live-credential",
        "voice": "Charon", "local_only": False,
        "providers": {
            "mode": mode,
            "pipeline": {"stt": "whisper@local", "llm": GEMINI, "tts": "kokoro"},
            "creds": {GEMINI: {"base_url": PRESETS["Google Gemini"],
                                "model": "test-only-model", "api_key": "", "catalog": "gemini"}},
        },
    }


class TemporaryConfig:
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.config = self.directory/"api_keys.json"
        for name, value in (("CONFIG_FILE", self.config), ("CONFIG_DIR", self.directory)):
            p = patch.object(cm, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.seed(fixture())
        registry.reset()
        self.addCleanup(registry.reset)

    def seed(self, values):
        self.config.write_text(json.dumps(values), encoding="utf-8")


class ConfigurationTests(TemporaryConfig, unittest.TestCase):
    def test_default_mode_is_live_even_with_saved_pipeline(self):
        cfg = fixture()
        del cfg["providers"]["mode"]
        self.seed(cfg)
        self.assertEqual(cm.get_provider_mode(), "gemini")
        self.assertEqual(cm.get_pipeline()["tts"], "kokoro")

    def test_restoring_mode_only_preserves_live_and_pipeline_configuration(self):
        before = fixture("pipeline")
        self.seed(before)
        cm.save_provider_mode("gemini")
        expected = deepcopy(before)
        expected["providers"]["mode"] = "gemini"
        self.assertEqual(cm.load_api_keys(), expected)

    def test_gemini_validation_and_initialization_share_existing_key(self):
        cfg = cm.get_provider_config(GEMINI)
        before = self.config.read_bytes()
        self.assertEqual(registry.missing_fields(GEMINI, cfg), [])
        provider = registry.build(GEMINI, cfg)
        self.assertEqual(provider.key, cm.get_gemini_key())
        self.assertEqual(self.config.read_bytes(), before)
        self.assertEqual(cfg["api_key"], "")

    def test_explicit_provider_key_wins_without_changing_live_key(self):
        cfg = cm.get_provider_config(GEMINI)
        cfg["api_key"] = "test-only-provider-override"
        self.assertEqual(registry.build(GEMINI, cfg).key, cfg["api_key"])
        self.assertEqual(cm.get_gemini_key(), fixture()["gemini_api_key"])

    def test_missing_both_keys_is_a_real_validation_error(self):
        cfg = fixture()
        cfg["gemini_api_key"] = ""
        self.seed(cfg)
        self.assertEqual(registry.missing_fields(GEMINI, cm.get_provider_config(GEMINI)), ["API key"])

    def test_gemini_key_never_supplies_other_hosts_or_services(self):
        for endpoint in ("https://api.openai.com/v1", "http://generativelanguage.googleapis.com/v1",
                         "https://generativelanguage.googleapis.com.attacker.invalid/v1",
                         "https://attacker.invalid/generativelanguage.googleapis.com",
                         "https://generativelanguage.googleapis.com:8443/v1"):
            self.assertFalse(resolve_config({"base_url": endpoint}).get("api_key"))
        self.assertEqual(registry.missing_fields("openai_compat@openai", {
            "base_url": PRESETS["OpenAI"], "model": "test-only-model"}), ["API key"])

    def test_changing_saved_key_invalidates_provider_cache(self):
        cfg = cm.get_provider_config(GEMINI)
        first = registry.build(GEMINI, cfg)
        cm.save_api_keys("test-only-replacement-credential")
        second = registry.build(GEMINI, cfg)
        self.assertIsNot(first, second)
        self.assertEqual(second.key, cm.get_gemini_key())

    def test_kokoro_is_an_independent_optional_tts_without_api_key(self):
        self.assertEqual(registry.get_declaration("kokoro")["kind"], "tts")
        self.assertEqual(registry.missing_fields("kokoro", {}), [])
        with patch("providers.tts_kokoro.KokoroTTS._init", side_effect=AssertionError("Model must stay lazy")):
            provider = registry.build("kokoro", {})
            self.assertIsNone(provider._pipeline)
        from providers.tts_kokoro import KokoroTTS
        for value in ("", "0", "false", "no", "off", False):
            self.assertFalse(KokoroTTS({"enabled": value}).enabled)
        self.assertEqual(cm.get_provider_mode(), "gemini")


def startup_class(**globals_override):
    """Execute the actual startup methods without main.py's GUI/device imports."""
    tree = ast.parse((ROOT/"main.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UltronLive")
    names = {"_engine_mode", "_resolve_engine_caps", "_open_session"}
    cls.body = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    module = ast.Module(body=[cls], type_ignores=[])
    scope = {"asynccontextmanager": asynccontextmanager,
             "_gemini_usable": lambda: bool(cm.get_gemini_key()),
             "_get_api_key": cm.get_gemini_key, **globals_override}
    exec(compile(module, str(ROOT/"main.py"), "exec"), scope)
    return scope["UltronLive"]


class StartupTests(TemporaryConfig, unittest.IsolatedAsyncioTestCase):
    async def test_live_startup_ignores_incomplete_pipeline_and_opens_live_session(self):
        fake_session = object()
        @asynccontextmanager
        async def connect(**kwargs):
            yield fake_session
        client = Mock(return_value=SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect))))
        app = startup_class(genai=SimpleNamespace(Client=client))()
        app.ui = SimpleNamespace(write_log=Mock())
        app._enhanced_live = False
        with patch.object(registry, "missing_fields", side_effect=AssertionError("Pipeline validated in Live mode")), \
             patch.object(registry, "build", side_effect=AssertionError("Pipeline built in Live mode")):
            app._engine_caps = app._resolve_engine_caps()
            self.assertIsNone(app._engine_caps)
            async with app._open_session("test-only-live-model", {}) as session:
                self.assertIs(session, fake_session)
        client.assert_called_once_with(api_key=cm.get_gemini_key(), http_options={"api_version": "v1beta"})
        app.ui.write_log.assert_not_called()

    async def test_pipeline_reports_real_missing_key_and_configuration_location(self):
        cfg = fixture("pipeline")
        cfg["gemini_api_key"] = ""
        self.seed(cfg)
        app = startup_class()()
        app.ui = SimpleNamespace(write_log=Mock())
        with patch.object(registry, "build", side_effect=AssertionError("Cannot build without required key")):
            self.assertIsNone(app._resolve_engine_caps())
        message = app.ui.write_log.call_args.args[0]
        self.assertIn(GEMINI, message)
        self.assertIn("API key", message)
        self.assertIn("THINKING", message)
        self.assertIn("GEMINI LIVE", message)
        self.assertEqual(cm.get_provider_mode(), "pipeline")  # no silent config switch

    async def test_configured_pipeline_accepts_shared_key_and_selects_kokoro(self):
        self.seed(fixture("pipeline"))
        llm = SimpleNamespace(caps={"tools": True})
        stt, tts = object(), SimpleNamespace(enabled=True)
        parts = {GEMINI: llm, "whisper@local": stt, "kokoro": tts}
        fake_engine = Mock()
        async def close():
            pass
        fake_engine.close = close
        app = startup_class()()
        app.ui = SimpleNamespace(write_log=Mock())
        app._ptt_enabled = True
        with patch.object(registry, "build", side_effect=lambda pid, cfg: parts[pid]), \
             patch("providers.engine_pipeline.PipelineEngine", return_value=fake_engine) as make:
            app._engine_caps = app._resolve_engine_caps()
            self.assertTrue(app._engine_caps["audio_out"])
            async with app._open_session("unused-in-pipeline", {}) as session:
                self.assertIs(session, fake_engine)
            self.assertEqual(make.call_args.args, (llm, stt, tts))


class GeminiStreamingTests(TemporaryConfig, unittest.IsolatedAsyncioTestCase):
    async def test_stalled_gemini_stream_retries_once_before_any_reply(self):
        inst = registry.build(GEMINI, cm.get_provider_config(GEMINI))
        inst.timeout = 0.02
        closed = asyncio.Event()

        async def stall(*_args):
            try:
                await asyncio.Event().wait()
                yield {"text": "late"}
            finally:
                closed.set()

        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": "Recovered."}}]}
        client = SimpleNamespace(post=AsyncMock(return_value=response))

        @asynccontextmanager
        async def connect(**_kwargs):
            yield client

        with patch.object(inst, "_stream_events", stall), patch.object(inst._httpx, "AsyncClient", connect):
            events = [event async for event in inst.chat([{"role": "user", "content": "Hello"}])]
        self.assertTrue(closed.is_set())
        self.assertEqual(events, [{"text": "Recovered."}])
        client.post.assert_awaited_once()
        body = client.post.call_args.kwargs["json"]
        self.assertEqual((body["model"], body["stream"]), (inst.model, False))

    async def test_stream_timeout_after_text_does_not_repeat_the_turn(self):
        inst = registry.build(GEMINI, cm.get_provider_config(GEMINI))

        async def partial(*_args):
            yield {"text": "Started."}
            raise TimeoutError

        client = SimpleNamespace(post=AsyncMock())

        @asynccontextmanager
        async def connect(**_kwargs):
            yield client

        with patch.object(inst, "_stream_events", partial), patch.object(inst._httpx, "AsyncClient", connect):
            stream = inst.chat([])
            self.assertEqual(await anext(stream), {"text": "Started."})
            with self.assertRaises(TimeoutError):
                await anext(stream)
        client.post.assert_not_awaited()


class SettingsTests(TemporaryConfig, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.qt = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        # Discovery stays real; suppress external catalog/voice prefetch and
        # deferred network/model preparation while constructing actual widgets.
        from gui.providers_panel import ProvidersOverlay
        self.Overlay = ProvidersOverlay
        for name in ("_fetch_models", "_prepare"):
            p = patch.object(ProvidersOverlay, name)
            p.start()
            self.addCleanup(p.stop)
        for target in ("providers.tts_system.prefetch", "providers.tts_piper.prefetch"):
            p = patch(target)
            p.start()
            self.addCleanup(p.stop)
        self.panels = []
        self.addCleanup(self.close_panels)

    def close_panels(self):
        self.qt.processEvents()
        for panel in self.panels:
            panel.close()
            panel.deleteLater()
        self.qt.processEvents()

    def panel(self):
        p = self.Overlay()
        self.panels.append(p)
        return p

    def test_optional_voice_can_be_changed_and_saved_without_switching_live(self):
        from PyQt6.QtWidgets import QComboBox, QLabel
        p = self.panel()
        self.assertEqual(p._mode, "gemini")
        self.assertTrue(p._card_gemini.isChecked())
        voices = next(w for w in p.findChildren(QComboBox) if w.findData("kokoro") >= 0)
        self.assertTrue(any("OPTIONAL PIPELINE VOICE" in w.text() for w in p.findChildren(QLabel)))
        self.assertTrue(any("does not change the conversation mode" in w.text() for w in p.findChildren(QLabel)))
        changed = Mock()
        p.changed.connect(changed)
        voices.setCurrentIndex(voices.findData("system_tts@system"))
        self.qt.processEvents()
        # Use the slot callback with an explicit current selection, independent
        # of widgets pending deletion from the previous redraw.
        selection = QComboBox()
        selection.addItem("Kokoro / ULTRON", "kokoro")
        p._slot_changed("tts", selection)
        self.qt.processEvents()
        p._prepare.assert_not_called()
        p._fetch_models.assert_not_called()
        p._apply()
        self.assertEqual(cm.get_provider_mode(), "gemini")
        self.assertEqual(cm.get_pipeline()["tts"], "kokoro")
        self.assertEqual(cm.get_gemini_key(), fixture()["gemini_api_key"])
        changed.assert_not_called()

    def test_inactive_pipeline_edits_do_not_change_live_engine_fingerprint(self):
        before = self.Overlay._engine_fingerprint()
        cm.save_pipeline(tts="system_tts@system")
        self.assertEqual(self.Overlay._engine_fingerprint(), before)
        cm.save_provider_mode("pipeline")
        self.assertNotEqual(self.Overlay._engine_fingerprint(), before)

    def test_ultron_mode_card_saves_and_reconnects_while_preserving_live_settings(self):
        from PyQt6.QtWidgets import QComboBox

        panel = self.panel()
        before_key = cm.get_gemini_key()
        changed = Mock()
        panel.changed.connect(changed)
        panel._card_ultron.click()
        self.qt.processEvents()
        self.assertEqual(panel._mode, "gemini_ultron")
        self.assertTrue(panel._card_ultron.isChecked())
        self.assertNotIn("kokoro", panel._edits)
        self.assertNotIn(GEMINI, panel._edits)
        panel._apply()
        self.assertEqual(cm.get_provider_mode(), "gemini_ultron")
        self.assertEqual(cm.get_ultron_voice(), "deep_vocal")
        self.assertEqual(cm.get_gemini_key(), before_key)
        changed.assert_called_once()
        reopened = self.panel()
        self.assertTrue(reopened._card_ultron.isChecked())
        voice = next(box for box in reopened.findChildren(QComboBox) if box.findData("deep_vocal") >= 0)
        voice.setCurrentIndex(voice.findData("kokoro"))
        self.qt.processEvents()
        self.assertIn("kokoro", reopened._edits)
        reopened._apply()
        self.assertEqual(cm.get_ultron_voice(), "kokoro")
        reopened = self.panel()
        reopened._card_gemini.click()
        self.qt.processEvents()
        reopened._apply()
        self.assertEqual(cm.get_provider_mode(), "gemini")

    def test_gemini_text_key_hint_matches_shared_key_and_missing_key_validation(self):
        from PyQt6.QtWidgets import QLabel
        for has_key in (True, False):
            cfg = fixture("pipeline")
            if not has_key:
                cfg["gemini_api_key"] = ""
            self.seed(cfg)
            p = self.panel()
            field = p._edits[GEMINI]["api_key"][1]
            self.assertEqual(field.required, not has_key)
            text = " ".join(w.text() for w in p.findChildren(QLabel))
            self.assertIn("not Gemini Live", text)
            if not has_key:
                self.assertIn("API key", p._footer.text())
                self.assertIn("THINKING", p._footer.text())

    def test_christopher_profiles_switch_apply_and_reopen_independently(self):
        from PyQt6.QtWidgets import QComboBox
        import subprocess
        import sys

        cm.save_providers(mode="gemini_ultron", ultron_voice="deep_vocal",
                          sidecar="", sidecar_first=False, coding="")
        before = cm.load_api_keys()
        for profile in ("deep_vocal_metallic", "deep_vocal"):
            panel = self.panel()
            changed = Mock()
            panel.changed.connect(changed)
            voice = next(box for box in panel.findChildren(QComboBox)
                         if box.findData("deep_vocal_metallic") >= 0)
            self.assertEqual(voice.itemText(voice.findData("deep_vocal")), "Deep-Vocal Christopher")
            self.assertEqual(voice.itemText(voice.findData("deep_vocal_metallic")),
                             "Deep-Vocal Christopher (ULTRON 0.65x)")
            voice.setCurrentIndex(voice.findData(profile))
            self.qt.processEvents()
            panel._apply()
            changed.assert_called_once()  # The running window requests a reconnect.
            self.assertEqual(cm.get_ultron_voice(), profile)
            reopened = self.panel()
            selected = next(box for box in reopened.findChildren(QComboBox)
                            if box.findData("deep_vocal_metallic") >= 0)
            self.assertEqual(selected.currentData(), profile)
            # A fresh interpreter must recover the saved choice from disk too.
            result = subprocess.run([sys.executable, "-c",
                "from pathlib import Path; from memory import config_manager as cm; "
                "import sys; cm.CONFIG_FILE = Path(sys.argv[1]); print(cm.get_ultron_voice())",
                str(self.config)], capture_output=True, text=True, timeout=10, cwd=ROOT)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), profile)
        self.assertEqual(cm.load_api_keys(), before)


if __name__ == "__main__":
    unittest.main()
