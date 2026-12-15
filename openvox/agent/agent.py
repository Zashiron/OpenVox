import contextlib
import dataclasses
import logging
import threading
import time

from openvox.agent.adapters import listen_once, speak_stream
from openvox.agent.config import AgentConfig
from openvox.agent.fsm import AgentState, AgentStateMachine
from openvox.agent.llm import invoke_llm
from openvox.agent.turn import Turn, ConversationHistory
from openvox.core.cancel import CancelToken

log = logging.getLogger(__name__)


class _Tee:
    """Wrap a text-chunk iterator, accumulating everything pulled through it."""
    def __init__(self, it): self._it = it; self.text = ""
    def __iter__(self):
        for c in self._it:
            self.text += c
            yield c


class VoiceAgent:
    """mic -> STT -> your LLM -> streaming TTS, with optional barge-in.

    The LLM contract is ``respond(user_text, history) -> str | Iterator[str]``
    where ``history`` holds the *prior* turns only; the current utterance is
    passed once, as ``user_text``.
    """

    def __init__(self, llm, stt, tts, *, voice=None, barge_in=None,
                 config: AgentConfig | None = None,
                 on_user_text=None, on_agent_text=None, on_state=None,
                 events=None, session_id: str | None = None) -> None:
        if not callable(llm):
            raise ValueError("llm must be callable: respond(user_text, history) -> str | Iterator[str]")
        cfg = dataclasses.replace(config) if config is not None else AgentConfig()
        if barge_in is not None:
            cfg.barge_in = barge_in
        self._llm = llm
        self._stt = stt
        self._tts = tts
        self._voice = voice
        self._cfg = cfg
        self._history = ConversationHistory(cfg.history_max_turns, cfg.history_max_chars)
        self._on_user_text = on_user_text
        self._on_agent_text = on_agent_text
        self._on_state = on_state
        self.fsm = AgentStateMachine(events=events, session_id=session_id, on_state=on_state)
        self._stop_token = CancelToken("agent stopped")
        self._active_handle = None
        self._active_source = None
        self._active_turn_cancel: CancelToken | None = None
        self._control_lock = threading.Lock()

    @property
    def state(self) -> AgentState:
        return self.fsm.state

    def _state(self, s):
        target = s if isinstance(s, AgentState) else AgentState(s)
        self.fsm.transition(target)

    def stop(self) -> None:
        """Request clean shutdown from any thread."""
        self._stop_token.cancel("agent stopped")
        with self._control_lock:
            tc = self._active_turn_cancel
            h = self._active_handle
            src = self._active_source
        if tc is not None:
            tc.cancel("agent stopped")
        if h is not None:
            with contextlib.suppress(Exception):
                h.stop()
        if src is not None:
            self._close_source(src)

    def _speak_and_watch(self, reply, *, cancel: CancelToken | None = None):
        """Speak reply (str or chunk iterator); return (spoken_text, interrupt|None).

        On a barge-in, ``spoken_text`` is what was actually played to the user
        (when the TTS handle reports it), not everything the LLM generated."""
        if isinstance(reply, str):
            handle = speak_stream(self._tts, reply, voice=self._voice)
            tee = None
            base_text = reply
        else:
            tee = _Tee(reply)
            handle = speak_stream(self._tts, tee, voice=self._voice)
            base_text = None
        with self._control_lock:
            self._active_handle = handle
        try:
            if self._cfg.barge_in:
                interrupt = self._watch_barge_in(handle)
            else:
                handle.wait()
                interrupt = None
        finally:
            with self._control_lock:
                if self._active_handle is handle:
                    self._active_handle = None
        generated = base_text if base_text is not None else (tee.text if tee else "")
        if interrupt:
            if cancel is not None:
                cancel.cancel("barge-in")
            heard = getattr(handle, "spoken_text", None)
            if isinstance(heard, str):
                return heard, interrupt
        return generated, interrupt

    def _watch_barge_in(self, handle):
        cancel = self._active_turn_cancel
        interrupted = threading.Event()
        result = {}
        # explicit, so we can close it to unblock the watcher. With a runtime
        # this is a second reader on the shared capture bus (same microphone,
        # echo-cancelled when the runtime has AEC), not a second device.
        open_source = getattr(self._stt, "open_source", None)
        if callable(open_source):
            source = open_source("barge-in")
        else:
            from openvox.stt.audio.sources import MicSource
            source = MicSource()

        def watch():
            speech_started = None   # start of the current utterance's partials
            stream = self._stt.stream(source)
            try:
                for event in stream:
                    if self._stop_token.cancelled:
                        break
                    txt = (event.text or "").strip()
                    if not txt:
                        continue
                    if event.is_partial:
                        if speech_started is None:
                            speech_started = time.monotonic()
                        if (not interrupted.is_set()
                                and time.monotonic() - speech_started >= self._cfg.barge_in_debounce_s):
                            interrupted.set()
                            if cancel is not None:
                                cancel.cancel("barge-in")
                            handle.stop()   # barge-in: cut within one audio block
                    elif interrupted.is_set():
                        result["text"] = txt   # the interrupting utterance
                        break
                    else:
                        # A short blip (cough, echo, "uh") ended before the
                        # debounce elapsed: forget it and keep watching for a
                        # real interruption for the rest of playback.
                        speech_started = None
            except Exception as exc:           # never let the watcher crash the turn,
                # but say so: a dead watcher means barge-in silently does nothing
                log.warning("barge-in watcher stopped: %s", exc)
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    try:
                        close()
                    except Exception:
                        pass

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        handle.wait()                           # returns when playback ends or was stopped
        if interrupted.is_set():
            th.join(timeout=self._cfg.barge_in_final_timeout_s)  # capture the interrupting final
        self._close_source(source)               # ALWAYS release the mic + unblock the watcher
        th.join(timeout=1.0)
        if th.is_alive():
            log.warning("barge-in watcher did not stop within 1s of closing the mic.")
        return result.get("text") if interrupted.is_set() else None

    def _close_source(self, source):
        try:
            source.close()
        except Exception:
            pass

    def _listen(self) -> str:
        open_source = getattr(self._stt, "open_source", None)
        if callable(open_source):
            src = open_source("stt")
            with self._control_lock:
                self._active_source = src
            try:
                return listen_once(self._stt, source=src)
            finally:
                with self._control_lock:
                    if self._active_source is src:
                        self._active_source = None
        return listen_once(self._stt)

    def run(self):
        cfg = self._cfg
        pending = None
        try:
            if cfg.greeting and not self._stop_token.cancelled:
                speak_stream(self._tts, cfg.greeting, voice=self._voice).wait()
            while not self._stop_token.cancelled:
                self._state(AgentState.LISTENING)
                user_text = pending if pending is not None else self._listen()
                pending = None
                if self._stop_token.cancelled:
                    break
                if not user_text:
                    continue
                if cfg.stop_phrase and user_text.strip().lower() == cfg.stop_phrase.strip().lower():
                    break
                if self._on_user_text:
                    self._on_user_text(user_text)
                prior = list(self._history)       # history BEFORE this turn
                turn_cancel = CancelToken()
                with self._control_lock:
                    self._active_turn_cancel = turn_cancel
                self._state(AgentState.THINKING)
                try:
                    reply = invoke_llm(self._llm, user_text, prior, cancel=turn_cancel)
                    self._state(AgentState.SPEAKING)
                    spoken, interrupt = self._speak_and_watch(reply, cancel=turn_cancel)
                except Exception as exc:
                    self._state(AgentState.ERROR)
                    if cfg.on_error == "raise":
                        raise
                    log.warning("Turn failed (%s); continuing.", exc)
                    self._state(AgentState.RECOVERING)
                    continue
                finally:
                    with self._control_lock:
                        if self._active_turn_cancel is turn_cancel:
                            self._active_turn_cancel = None
                if self._on_agent_text and spoken:
                    self._on_agent_text(spoken)
                self._history.append(Turn("user", user_text))
                self._history.append(Turn("assistant", spoken, interrupted=bool(interrupt)))
                if interrupt:
                    self._state(AgentState.INTERRUPTED)
                    pending = interrupt
        except KeyboardInterrupt:
            pass
        finally:
            if self.fsm.state not in (AgentState.STOPPING, AgentState.SHUTDOWN):
                self.fsm.transition(AgentState.STOPPING, "run finished")
            if self.fsm.state is AgentState.STOPPING:
                self.fsm.transition(AgentState.SHUTDOWN, "shutdown complete")
