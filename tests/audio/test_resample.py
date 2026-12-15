import numpy as np
import pytest

from openvox.audio.resample import StreamResampler, resample

PAIRS = [(48000, 16000), (44100, 16000), (16000, 24000), (24000, 16000), (22050, 48000)]


@pytest.mark.parametrize("src,dst", PAIRS)
def test_tone_is_preserved(src, dst):
    x = np.sin(2 * np.pi * 440 * np.arange(src) / src).astype(np.float32)
    y = resample(x, src, dst)
    assert len(y) == dst
    ref = np.sin(2 * np.pi * 440 * np.arange(len(y)) / dst)
    assert np.max(np.abs(y[200:-200] - ref[200:-200])) < 1e-3


@pytest.mark.parametrize("src,dst", [(48000, 16000), (24000, 16000)])
def test_content_above_new_nyquist_is_removed(src, dst):
    f = 0.45 * src                         # far above dst/2
    x = np.sin(2 * np.pi * f * np.arange(src) / src).astype(np.float32)
    y = resample(x, src, dst)
    assert np.sqrt(np.mean(y[200:-200] ** 2)) < 1e-3


@pytest.mark.parametrize("src,dst", PAIRS)
def test_streaming_equals_batch(src, dst):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(src // 2).astype(np.float32)
    r = StreamResampler(src, dst)
    parts, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 900))
        parts.append(r.process(x[i:i + n]))
        i += n
    parts.append(r.flush())
    y = np.concatenate(parts)
    np.testing.assert_allclose(y, resample(x, src, dst), atol=1e-5)


def test_identity_and_validation():
    x = np.arange(10, dtype=np.float32)
    np.testing.assert_array_equal(resample(x, 16000, 16000), x)
    with pytest.raises(ValueError):
        resample(np.zeros((4, 2), dtype=np.float32), 48000, 16000)
