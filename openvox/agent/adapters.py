def listen_once(stt, *, source=None) -> str:
    """Consume the STT stream until one finalized (non-empty) utterance and
    return its text. Returns '' if the stream ends without a final.

    The stream is closed explicitly on return so the microphone is released
    immediately rather than whenever the generator is garbage-collected."""
    stream = stt.stream(source)
    try:
        for event in stream:
            if not event.is_partial and event.text and event.text.strip():
                return event.text.strip()
        return ""
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()


def speak_stream(tts, text_or_iter, *, voice=None):
    """Speak a string or a stream of text chunks; returns the TTS SpeechHandle
    (with stop()/wait()) so the caller controls playback and barge-in."""
    return tts.say_stream(text_or_iter, voice=voice)
