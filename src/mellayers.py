"""Layers of models that take raw audio and make their own mel spectrogram
(metadata "mel_in_model": true), copied from audio-training's mellayer.py,
custommel.py and badwinner2.py so they match how the model was trained.

The mel filter bank isn't saved with the model, MelSpectrogram rebuilds it from
mel_f when it loads, so mel_f here must stay the same as audio-training's.
MagTransform has the same registered name as identify_tracks' and the
magtransform modules' (MyLayers>MagTransform) and keras uses a registered
class first, so load_model registers these while loading."""

import librosa
import numpy as np
import tensorflow as tf


def get_mel_multiplier(break_freq):
    """The mel scale constant for any break frequency, 2595.0244 for 700Hz"""
    return break_freq / np.log10(2.0)


def hz_to_mel(frequencies, break_freq):
    frequencies = np.array(frequencies)
    return get_mel_multiplier(break_freq) * np.log10(1.0 + frequencies / break_freq)


def mel_frequencies(n_mels, fmin, fmax, break_freq):
    mels = np.linspace(
        hz_to_mel(fmin, break_freq), hz_to_mel(fmax, break_freq), n_mels
    )
    return break_freq * (10.0 ** (mels / get_mel_multiplier(break_freq)) - 1.0)


def mel_f(sr, n_mels, fmin, fmax, n_fft, break_freq):
    """Slaney normalised triangular mel filters, [n_mels, 1 + n_fft // 2]"""
    n_mels = int(n_mels)
    weights = np.zeros((n_mels, int(1 + n_fft // 2)), dtype=np.float32)
    fftfreqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    mel_centres = mel_frequencies(n_mels + 2, fmin, fmax, break_freq)
    fdiff = np.diff(mel_centres)
    ramps = np.subtract.outer(mel_centres, fftfreqs)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_centres[2 : n_mels + 2] - mel_centres[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


class MelSpectrogram(tf.keras.layers.Layer):
    """[batch, samples] raw audio to [batch, n_mels, frames, channels] mels"""

    def __init__(
        self,
        sr=48000,
        n_fft=4096,
        hop_length=273,
        n_mels=160,
        fmin=100,
        fmax=11000,
        break_freq=1000,
        power=True,
        channels=3,
        spec_augment=False,
        **kwargs,
    ):
        kwargs["dtype"] = "float32"
        super().__init__(**kwargs)
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.break_freq = break_freq
        self.power = power
        self.channels = channels
        # only used while training, kept so the config round trips
        self.spec_augment = spec_augment
        self.mel_weights = tf.constant(
            mel_f(sr, n_mels, fmin, fmax, n_fft, break_freq), dtype=tf.float32
        )

    def call(self, inputs, training=None):
        raw = tf.cast(inputs, tf.float32)
        stft = tf.signal.stft(
            raw,
            self.n_fft,
            self.hop_length,
            fft_length=self.n_fft,
            window_fn=tf.signal.hann_window,
            pad_end=False,
        )
        spec = tf.math.abs(stft)
        if self.power:
            spec = tf.math.square(spec)
        mel = tf.einsum("mf,btf->bmt", self.mel_weights, spec)
        return tf.repeat(tf.expand_dims(mel, axis=-1), self.channels, axis=-1)

    def compute_output_shape(self, input_shape):
        frames = None
        if input_shape[-1] is not None:
            frames = 1 + (input_shape[-1] - self.n_fft) // self.hop_length
        return (input_shape[0], self.n_mels, frames, self.channels)

    def get_config(self):
        config = super().get_config()
        config.update(
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            break_freq=self.break_freq,
            power=self.power,
            channels=self.channels,
            spec_augment=self.spec_augment,
        )
        return config


class MagTransform(tf.keras.layers.Layer):
    """pow(x, sigmoid(-mag_scale)), audio-training's badwinner2.MagTransform"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mag_scale = self.add_weight(
            initializer=tf.keras.initializers.Constant(value=1.23),
            name="mag_scale",
            dtype="float32",
            shape=[],
            trainable=True,
        )

    def call(self, inputs):
        exponent = 1.0 / (1.0 + tf.math.exp(self.mag_scale))
        return tf.math.pow(inputs, exponent)


CUSTOM_OBJECTS = {
    "cacophony>MelSpectrogram": MelSpectrogram,
    "MelSpectrogram": MelSpectrogram,
    "MyLayers>MagTransform": MagTransform,
    "MagTransform": MagTransform,
}


def windows(start, end, length, stride, duration):
    """Model windows over a track, as audio-training's addtracks.windows. A
    track shorter than the window gets one window centred on it, kept inside
    the recording. Longer tracks get the fewest windows at most stride apart
    that cover the track, spread evenly from its start to its end"""
    end = min(end, duration)
    gaps = int(np.ceil(round((end - start - length) / stride, 3)))
    if end - start <= length or gaps <= 0:
        centre = (start + end) / 2
        w_start = max(0, min(centre - length / 2, duration - length))
        return [(w_start, w_start + length)]
    step = (end - start - length) / gaps
    return [(start + i * step, start + i * step + length) for i in range(gaps + 1)]


def raw_sample(frames, sr, start, length):
    """length seconds of audio from start, padded either side if the
    recording is shorter, peak normalised to [-1, 1] as in training"""
    size = int(round(length * sr))
    first = max(0, int(round(start * sr)))
    chunk = frames[first : first + size]
    missing = size - len(chunk)
    if missing > 0:
        chunk = np.pad(chunk, (missing // 2, missing - missing // 2))
    chunk = chunk / max(float(np.max(np.abs(chunk))), 1e-6)
    return chunk.astype(np.float32)


def load_raw_samples(frames, sr, tracks, length, stride, fmin, fmax):
    """Per track the raw model windows, empty for tracks outside fmin - fmax"""
    duration = len(frames) / sr
    samples = []
    for t in tracks:
        if t.freq_start > fmax or t.freq_end < fmin:
            samples.append([])
            continue
        samples.append(
            [
                raw_sample(frames, sr, w_start, length)
                for w_start, _ in windows(t.start, t.end, length, stride, duration)
            ]
        )
    return samples
