from pathlib import Path
import copy
import librosa
import tensorflow as tf
import numpy as np
import logging
import sys
import json
import audioread.ffdec  # Use ffmpeg decoder
import math
from custommel import mel_spec
from mellayers import load_raw_samples, windows as mel_windows
import cv2

CALL_LENGTH = 1

DEFAULT_SPECIES = ["kiwi", "whistler", "morepork"]
NON_BIRD = ["human", "noise", "insect", "animal"]
# tracks whose top frequency (Hz) is below this can only be the birds in
# LOW_FREQ_BIRDS (eBird codes) or non birds, nothing else calls that low
LOW_FREQ_MAX = 1200
LOW_FREQ_BIRDS = {
    "morepo2",  # morepork
    "ausbit1",  # australasian bittern, booms
    # kiwi, female calls are low and hoarse
    "kiwi",
    "kiwi1",
    "nibkiw1",
    "okbkiw1",
    "sobkiw1",
    "sobkiw2",
    "sobkiw3",
    "liskiw1",
    "grskiw1",
    "x01059",
    # ducks, quacks and paradise shelduck honks
    "duck",
    "mallar3",
    "pabduc1",  # grey duck
    "x00458",
    "parshe1",
    "bluduc1",
    "aussho1",
    "gretea1",
    # kereru coos
    "nezpig2",
    "nezpig1",
    "noipig1",
    "nezpig3",
    "kakapo2",  # kakapo booms
}
SPECIFIC_NOISE = ["insect"]

DEFAULT_BIRDS = ["bird"]
DEFAULT_BIRDS.extend(DEFAULT_SPECIES)
SIGNAL_WIDTH = 0.25
MAX_FRQUENCY = 48000 / 2


# tensorflow refuces to load without this
@tf.keras.utils.register_keras_serializable(package="MyLayers", name="MagTransform")
class MagTransform(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(MagTransform, self).__init__(**kwargs)
        self.a = self.add_weight(
            initializer=tf.keras.initializers.Constant(value=0.0),
            name="a-power",
            dtype="float32",
            shape=(),
            trainable=True,
        )

    def call(self, inputs):
        c = tf.math.pow(inputs, tf.math.sigmoid(self.a))
        return c


# roughly the max possible chirps
# assuming no more than 3 birds at any given moment
def get_max_chirps(length):
    return int(length / (SIGNAL_WIDTH + 0.01))


def load_recording(file, resample=48000):
    try:
        # librosa.load(file) giving strange results
        aro = audioread.ffdec.FFmpegAudioFile(file)
        frames, sr = librosa.load(aro, sr=None)
        aro.close()
        if resample is not None and resample != sr:
            frames = librosa.resample(frames, orig_sr=sr, target_sr=resample)
            sr = resample
        return frames, sr
    except:
        logging.error("Could not load %s", file, exc_info=True)
        # for some reason the original exception causes docker to hang
        raise Exception(f"Could not load {file}")


def load_samples(
    frames,
    sr,
    tracks,
    segment_length,
    stride,
    hop_length=281,
    mean_sub=False,
    use_mfcc=False,
    mel_break=1000,
    htk=True,
    n_mels=160,
    fmin=50,
    fmax=11000,
    channels=1,
    power=2,
    db_scale=False,
    filter_freqs=False,
    filter_below=None,
    normalize=True,
    n_fft=4096,
    pad_short_tracks=False,
):
    logging.debug(
        "Loading samples with length %s stride %s hop length %s and mean_sub %s mfcc %s break %s htk %s n mels %s fmin %s fmax %s filtering freqs %s filter below %s n_fft %s pad short tracks %s",
        segment_length,
        stride,
        hop_length,
        mean_sub,
        use_mfcc,
        mel_break,
        htk,
        n_mels,
        fmin,
        fmax,
        filter_freqs,
        filter_below,
        n_fft,
        pad_short_tracks,
    )
    mels = []
    i = 0
    # hop_length = 640  # feature frame rate of 75

    sample_size = int(sr * segment_length)
    jumps_per_stride = int(sr * stride)
    length = len(frames) / sr
    end = segment_length
    mel_samples = []
    for t in tracks:
        track_data = []
        if t.freq_start > fmax or t.freq_end < fmin:
            mel_samples.append(track_data)
            # no need to id these tracks
            continue
        start = 0
        end = start + segment_length

        sr_end = int(t.end * sr)
        sr_start = int(sr * t.start)

        if pad_short_tracks:
            end = min(end, t.length)
            track_frames = frames[sr_start:sr_end]
        else:
            missing = sample_size - (sr_end - sr_start)
            if missing > 0:
                offset = missing // 2
                sr_start = sr_start - offset

                if sr_start <= 0:
                    sr_start = 0
                    sr_end = sr_start + sample_size
                    sr_end = min(sr_end, len(frames))
                else:
                    end_offset = sr_end + missing - offset
                    if end_offset > len(frames):
                        end_offset = len(frames)
                        sr_start = end_offset - sample_size
                        sr_start = max(sr_start, 0)
                    sr_end = end_offset
                assert sr_end - sr_start == sample_size

            track_frames = frames[sr_start:sr_end]

        sr_start = 0
        sr_end = min(sr_end, sample_size)
        if filter_freqs:
            track_frames = butter_bandpass_filter(
                track_frames, t.freq_start, t.freq_end, sr
            )
        elif filter_below and t.freq_end < filter_below:
            logging.info(
                "Filter freq below %s %s %s", filter_below, t.freq_start, t.freq_end
            )
            track_frames = butter_bandpass_filter(
                track_frames, t.freq_start, t.freq_end, sr
            )
        while True:
            data = track_frames[sr_start:sr_end]
            if len(data) != sample_size:
                extra_frames = sample_size - len(data)
                offset = np.random.randint(0, extra_frames)
                data = np.pad(data, (offset, extra_frames - offset))
            if normalize:
                data = normalize_data(data)
            spect = get_spect(
                data,
                sr,
                hop_length,
                mean_sub,
                use_mfcc,
                mel_break,
                htk,
                n_mels,
                fmin,
                fmax,
                n_fft,
                power,
                db_scale,
                channels,
                # pass_freqs=[t.freq_start, t.freq_end],
            )

            track_data.append(spect)
            start = start + stride
            end = start + segment_length
            sr_start = int(start * sr)
            sr_end = min(int(end * sr), sr_start + sample_size)
            # always take 1 sample
            if end > t.length:
                break

        mel_samples.append(track_data)
    return mel_samples


def normalize_data(x):
    min_v = np.min(x, -1, keepdims=True)
    x = x - min_v
    max_v = np.max(x, -1, keepdims=True)
    x = x / max_v + 0.000001
    x = x - 0.5
    x = x * 2
    return x


def get_spect(
    data,
    sr,
    hop_length,
    mean_sub,
    use_mfcc,
    mel_break,
    htk,
    n_mels,
    fmin,
    fmax,
    n_fft,
    power,
    db_scale,
    channels=1,
    pass_freqs=None,
):
    if not htk:
        mel = librosa.feature.melspectrogram(
            y=data,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            fmin=50,
            fmax=11000,
            n_mels=n_mels,
        )
    else:
        # if pass_freqs is not None:
        #     data = butter_bandpass_filter(data, pass_freqs[0], pass_freqs[1], sr)

        spectogram = np.abs(librosa.stft(data, n_fft=n_fft, hop_length=hop_length))
        # bins = 1 + n_fft / 2
        # max_f = sr / 2
        # gap = max_f / bins
        # if low_pass is not None:
        #     min_bin = low_pass // gap
        #     spectogram[: int(min_bin)] = 0
        #
        # if high_pass is not None:
        #     max_bin = high_pass // gap
        #     spectogram[int(max_bin) :] = 0
        mel = mel_spec(
            spectogram,
            sr,
            n_fft,
            hop_length,
            n_mels,
            50 if fmin is None else fmin,
            11000 if fmin is None else fmax,
            mel_break,
            power=power,
        )
    if db_scale:
        mel = librosa.power_to_db(mel, ref=np.max)
    mel = tf.expand_dims(mel, axis=2)

    if use_mfcc:
        mfcc = librosa.feature.mfcc(
            y=data,
            sr=sr,
            hop_length=hop_length,
            htk=True,
            fmin=50,
            fmax=11000,
            n_mels=80,
        )
        mfcc = tf.image.resize_with_pad(mfcc, *mel.shape)
        mel = tf.concat((mel, mfcc), axis=0)
    # end = start + sample_size
    if mean_sub:
        mel_m = tf.reduce_mean(mel, axis=1)
        mel_m = tf.expand_dims(mel_m, axis=1)
        mel = mel - mel_m
    if channels > 1:
        mel = tf.repeat(mel, channels, axis=2)
    return mel


def get_chirp_samples(rec_data, tracks, sr=32000, stride=1, length=5):
    start = 0

    samples = []
    sr_length = int(length * sr)
    sr_stride = stride * sr
    for track in tracks:
        track_samples = []
        start = track.start * sr
        start = int(start)
        while True:
            end = start + sr_length
            s = rec_data[start:end]
            if len(s) < length * sr:
                s = np.pad(s, (0, int(length * sr - len(s))))
            start += sr_stride
            track_samples.append(s)
            if end / sr > track.end:
                break
        samples.append(track_samples)
    return samples


def chirp_embeddings(file, tracks, stride=5):
    import tensorflow_hub as hub

    rec_data, sr = load_recording(file, resample=32000)
    samples = get_chirp_samples(rec_data, tracks, sr=sr, stride=stride)
    # Load the model.
    model = hub.load("https://tfhub.dev/google/bird-vocalization-classifier/1")

    embeddings = []
    for track_sample in samples:
        track_embeddings = []
        for s in track_sample:
            logits, embedding = model.infer_tf(s[np.newaxis, :])
            track_embeddings.append(embedding[0])
        embeddings.append(track_embeddings)
    return embeddings


def yamn_embeddings(file, stride=1):
    import tensorflow_hub as hub

    rec_data, sr = load_recording(file, resample=16000)
    samples = get_chirp_samples(rec_data, sr=sr, stride=stride, length=3)
    # Load the model.
    model = hub.load("https://tfhub.dev/google/yamnet/1")
    # model = hub.load("https://tfhub.dev/google/bird-vocalization-classifier/1")

    embeddings = []
    for s in samples:
        logits, embedding, _ = model(s)
        embeddings.append(embedding)
    return np.array(embeddings), len(rec_data) / sr


def get_nfft(sr):
    # closest power of 2 to sr // 10 (4096 at 48kHz)
    return int(math.pow(2, round(math.log2(sr // 10))))


def get_end(frames, sr):
    hop_length = 281
    n_fft = get_nfft(sr)
    spectogram = np.abs(librosa.stft(frames, n_fft=n_fft, hop_length=hop_length))
    mel = mel_spec(
        spectogram,
        sr,
        n_fft,
        hop_length,
        120,
        50,
        11000,
        1750,
        power=1,
    )
    start = 0
    chunk_length = sr // hop_length
    # this is roughtly a third of our spectogram used for classification
    end = start + chunk_length
    file_length = len(frames) / sr
    while end < mel.shape[1]:
        data = mel[:, start:end]
        if np.amax(data) == np.amin(data):
            # end of data
            return start * hop_length // sr
        start = end
        end = start + chunk_length
    return file_length


def classify(
    file,
    models,
    analyse_tracks,
    meta_data=None,
    split_long_tracks=False,
    tracks_by_prediction=True,
):
    frames, sr = load_recording(file)
    raw_length = len(frames) / sr
    length = get_end(frames, sr)
    signals = signal_noise(frames[: int(sr * length)], sr, 281)
    # want to use signals for chrips
    if analyse_tracks:
        if meta_data is None:
            return None
        meta_tracks = [t for t in meta_data["Tracks"]]
        tracks = []
        for t in meta_tracks:
            freq_start = t.get("minFreq", 0)
            freq_end = t.get("maxFreq", MAX_FRQUENCY)
            # add to signals also???
            signal = Signal(t["start"], t["end"], freq_start, freq_end)
            signal.track_id = t["id"]
            tracks.append(signal)
    else:
        tracks = [s.copy() for s in signals]

        tracks = get_tracks_from_signals(tracks, length, split_long_tracks)
    if len(tracks) == 0:
        return [], length, [], raw_length, []
    if analyse_tracks and tracks_by_prediction:
        # keep human made tracks (and their ids) as they are
        logging.info("Not splitting tracks by prediction as analysing existing tracks")
        tracks_by_prediction = False
    track_data = None
    mel_data = None
    bird_labels = set()

    pre_models = []
    mean_models = []
    for model in models:
        if model.pre_model:
            pre_models.append(model)
        else:
            mean_models.append(model)

    grouped_models = [mean_models]
    if len(pre_models) > 0:
        grouped_models.append(pre_models)
    for predict_models in grouped_models:
        if len(predict_models) > 1:
            logging.info("Meaning predictions as have multiple models")
        meta = predict_models[0].meta
        filter_freqs = meta.get("filter_freq", False)
        filter_below = meta.get("filter_below", None)

        ebird_ids = meta.get("ebird_ids")
        labels = meta.get("labels")
        # the model's outputs, original_thresholds are keyed by these
        model_ebird_labels = meta.get("ebird_labels", labels)
        multi_label = meta.get("multi_label")
        segment_length = meta.get("segment_length", 3)
        segment_stride = meta.get("segment_stride", 1.5)
        hop_length = meta.get("hop_length", 640)
        mean_sub = meta.get("mean_sub", False)
        model_name = meta.get("name", False)
        use_mfcc = meta.get("use_mfcc", False)
        n_mels = meta.get("n_mels", 160)

        pad_short = meta.get("pad_short_tracks", False)
        mel_break = meta.get("break_freq", 1750)
        htk = meta.get("htk", False)
        fmin = meta.get("fmin", 50)
        fmax = meta.get("fmax", 11000)
        power = meta.get("power", 2)
        db_scale = meta.get("db_scale", True)
        model_bird_labels = meta.get("bird_labels", DEFAULT_BIRDS)
        bird_species = meta.get("bird_species", DEFAULT_SPECIES)
        channels = meta.get("channels", 1)
        prob_thresh = meta.get("threshold", 0.7)
        # bird_thresh = meta.get("bird_thresh", 0.5)
        n_fft = meta.get("n_fft", 4096)
        pre_model = meta.get("pre_model", False)
        # raw audio in, the model makes its own mel
        mel_in_model = meta.get("mel_in_model", False)
        # tag a track bird when no bird label passes its threshold but at
        # least bird_min_labels bird labels score bird_min_score
        # (freezemodel.py), a bird is there but the model isn't sure which.
        # Multi label models only, 0 turns it off
        bird_min_labels = meta.get("bird_min_labels", 2)
        bird_min_score = meta.get("bird_min_score", 0.2)
        bird_labels.update(model_bird_labels)
        if n_fft is None:
            n_fft = 4096
        normalize = meta.get("normalize", True)
        # per label thresholds (freezemodel.py makes them from the
        # validation set's original_thresholds), a flat "threshold" in the
        # metadata overrides them
        label_thresholds = None
        if meta.get("threshold") is None and meta.get("thresholds"):
            label_thresholds = meta["thresholds"]
            prob_thresh = 0.5
        window_thresholds = [
            (
                prob_thresh
                if label_thresholds is None
                else label_thresholds.get(model_ebird_labels[i], prob_thresh)
            )
            for i in range(len(labels))
        ]
        if mel_in_model:
            # 3s windows of raw audio, the overlap the training's predicttracks uses
            # not raw_length, that's the recording length classify returns
            window_length = predict_models[0].model.input_shape[1] / sr
            window_stride = window_length - meta.get("window_overlap", 1.0)
            data = load_raw_samples(
                frames, sr, tracks, window_length, window_stride, fmin, fmax
            )
        elif model_name == "embeddings":
            data = chirp_embeddings(file, tracks, segment_stride)
        else:
            if track_data is None:
                track_data = load_samples(
                    frames,
                    sr,
                    tracks,
                    segment_length,
                    segment_stride,
                    hop_length,
                    mean_sub=mean_sub,
                    use_mfcc=use_mfcc,
                    htk=htk,
                    mel_break=mel_break,
                    n_mels=n_mels,
                    fmin=fmin,
                    fmax=fmax,
                    channels=channels,
                    power=power,
                    db_scale=db_scale,
                    filter_freqs=filter_freqs,
                    filter_below=filter_below,
                    normalize=normalize,
                    n_fft=n_fft,
                    pad_short_tracks=pad_short,
                )
            else:
                logging.info(
                    "Re using track data this will cuase problems if the STFT settings are not the same for multiple models"
                )
            data = track_data
        if len(data) == 0:
            return [], length, [], raw_length, []

        for d, t in zip(data, tracks):
            if len(d) == 0:
                continue
            if "efficientnet" in model_name.lower() and not mel_in_model:
                d = np.repeat(d, 3, -1)

            all_predictions = []
            for model in predict_models:
                predictions = model.model.predict(np.array(d))
                all_predictions.append(predictions)

            # mean across models (ensemble), still one row per window
            predictions = np.mean(all_predictions, axis=0)
            if mel_in_model:
                window_times = [
                    (max(w_start, t.start), min(w_end, t.end))
                    for w_start, w_end in mel_windows(
                        t.start, t.end, window_length, window_stride, raw_length
                    )
                ]
            else:
                window_times = get_window_times(
                    t, len(predictions), segment_length, segment_stride
                )

            confident = [
                f"window {w} ({w_start:.1f}-{w_end:.1f}s): "
                + ", ".join(
                    f"{labels[i]} {window_pred[i]:.0%}"
                    for i in np.argsort(window_pred)[::-1]
                    if window_pred[i] > 0.2
                )
                for w, (window_pred, (w_start, w_end)) in enumerate(
                    zip(predictions, window_times)
                )
                if np.any(window_pred > 0.2)
            ]
            logging.info(
                "%s track %.1f-%.1fs predictions over 20%%: %s",
                model_name,
                t.start,
                t.end,
                "; ".join(confident) or "none",
            )

            if tracks_by_prediction:
                t.window_predictions.append(
                    WindowPredictions(
                        model_name,
                        pre_model,
                        labels,
                        ebird_ids,
                        window_thresholds,
                        predictions,
                        window_times,
                        multi_label=multi_label,
                        bird_min_labels=bird_min_labels,
                        bird_min_score=bird_min_score,
                    )
                )
                continue

            prediction = np.mean(predictions, axis=0)
            max_p = None
            result = ModelResult(model_name, pre_model)
            t.results.append(result)

            sorted_args = np.argsort(prediction)
            clarity = prediction[sorted_args[-1]] - prediction[sorted_args[-2]]
            # this could be simpler if we assume not doing a multi label model
            for i, p in enumerate(prediction):
                if max_p is None or p > max_p[1]:
                    max_p = (i, p)
                label_thresh = prob_thresh
                if label_thresholds is not None:
                    label_thresh = label_thresholds.get(
                        model_ebird_labels[i], prob_thresh
                    )
                if p >= label_thresh:
                    ebird_id = None
                    if ebird_ids is not None:
                        ebird_id = ebird_ids[i]
                    result.add_prediction(
                        labels[i], p, ebird_id, clarity, threshold_used=label_thresh
                    )

            if bird_min_labels and multi_label:
                named_bird = any(
                    p.what not in NON_BIRD and p.what != "bird"
                    for p in result.predictions
                )
                bird_scores = [
                    p
                    for p, label in zip(prediction, labels)
                    if label not in NON_BIRD and label != "bird" and p >= bird_min_score
                ]
                if not named_bird and len(bird_scores) >= bird_min_labels:
                    result.add_prediction(
                        "bird",
                        float(max(bird_scores)),
                        None,
                        clarity,
                        threshold_used=bird_min_score,
                    )

            if len(result.predictions) == 0:
                # use max prediction
                ebird_id = None
                if ebird_ids is not None:
                    ebird_id = ebird_ids[max_p[0]]
                result.raw_prediction = Prediction(
                    labels[max_p[0]], max_p[1], ebird_id, clarity
                )

    # when tracks_by_prediction tracks hold window_predictions only, call
    # split_tracks_by_prediction (after any location filtering) to make results
    return tracks, length, signals, raw_length, list(bird_labels)


class WindowPredictions:
    # per window predictions of one model (group) over a track
    def __init__(
        self,
        model_name,
        pre_model,
        labels,
        ebird_ids,
        thresholds,
        predictions,
        times,
        multi_label=False,
        bird_min_labels=0,
        bird_min_score=0.2,
    ):
        self.model_name = model_name
        self.pre_model = pre_model
        self.labels = list(labels)
        self.ebird_ids = None if ebird_ids is None else list(ebird_ids)
        # a threshold per label (or one for all)
        self.thresholds = np.broadcast_to(
            np.asarray(thresholds, dtype=float), (len(self.labels),)
        ).copy()
        self.predictions = np.asarray(predictions, dtype=float)
        # list of (start, end) in recording seconds, one per prediction row
        self.times = times
        self.multi_label = multi_label
        self.bird_min_labels = bird_min_labels
        self.bird_min_score = bird_min_score
        # label indexes filtered out by location
        self.filtered = set()
        # set by filter_low_frequency, only LOW_FREQ_BIRDS and non birds count
        self.low_frequency = False
        # label indexes not allowed on a low frequency track
        self.excluded = set()
        self.prepared = False

    def filter_labels(self, filtered):
        self.filtered = set(filtered)
        self.prepared = False

    def add_bird_label(self):
        if "bird" in self.labels:
            return self.labels.index("bird")
        self.labels.append("bird")
        if self.ebird_ids is not None:
            self.ebird_ids.append(None)
        self.thresholds = np.append(self.thresholds, self.bird_min_score)
        self.predictions = np.concatenate(
            [self.predictions, np.zeros((len(self.predictions), 1))], axis=1
        )
        return len(self.labels) - 1

    def prepare(self):
        """Works out, after location filtering, which labels each window is over
        threshold for (self.over), with the confidence (self.confidence) and
        threshold used (self.threshold_used) for each window and label.
        Filtered species never count, their confidence goes to generic bird.
        As the mean predictions do, multi label models count a window as bird
        when no named bird passes but bird_min_labels score bird_min_score"""
        if self.prepared:
            return
        filtered = sorted(self.filtered)
        use_bird_min = self.multi_label and self.bird_min_labels
        if len(filtered) > 0 or use_bird_min:
            bird_i = self.add_bird_label()
        n = len(self.predictions)
        confidence = self.predictions.copy()
        over = confidence >= self.thresholds
        threshold_used = np.tile(self.thresholds, (n, 1))
        self.filtered_over = np.zeros_like(over)
        self.filtered_over[:, filtered] = over[:, filtered]
        over[:, filtered] = False

        if len(filtered) > 0:
            boost = np.max(
                np.where(
                    self.filtered_over[:, filtered], confidence[:, filtered], 0
                ),
                axis=1,
            )
            boosted = boost > 0
            confidence[boosted, bird_i] = np.maximum(
                confidence[boosted, bird_i], boost[boosted]
            )
            over[boosted, bird_i] = True

        if use_bird_min:
            named = [
                i
                for i, label in enumerate(self.labels)
                if label not in NON_BIRD and label != "bird"
            ]
            if len(named) > 0:
                scores = self.predictions[:, named]
                passing = scores >= self.bird_min_score
                rule = (
                    ~np.any(over[:, named], axis=1)
                    & (np.sum(passing, axis=1) >= self.bird_min_labels)
                    & ~over[:, bird_i]
                )
                best = np.max(np.where(passing, scores, 0), axis=1)
                confidence[rule, bird_i] = np.maximum(
                    confidence[rule, bird_i], best[rule]
                )
                over[rule, bird_i] = True
                threshold_used[rule, bird_i] = self.bird_min_score

        self.excluded = set()
        if self.low_frequency:
            self.excluded = {
                i
                for i, label in enumerate(self.labels)
                if not low_freq_allowed(
                    label, None if self.ebird_ids is None else self.ebird_ids[i]
                )
            }
            excluded = sorted(self.excluded)
            self.filtered_over[:, excluded] |= over[:, excluded]
            over[:, excluded] = False

        self.confidence = confidence
        self.over = over
        self.threshold_used = threshold_used
        self.prepared = True

    def windows_in(self, start, end):
        # windows centred inside start - end, or the closest one
        mids = np.array([(s + e) / 2 for s, e in self.times])
        inside = np.flatnonzero((mids >= start) & (mids <= end))
        if len(inside) == 0:
            inside = [int(np.argmin(np.abs(mids - (start + end) / 2)))]
        return list(inside)


def get_window_times(track, n_windows, segment_length, stride):
    # mirrors the windows load_samples takes over a track
    times = []
    for i in range(n_windows):
        start = track.start + i * stride
        end = min(start + segment_length, track.end)
        times.append((start, max(start, end)))
    return times


def add_window_result(track, window_preds, indexes, only_labels=None):
    """Adds a model result to track from the given windows, each label's
    confidence is its best window over threshold, not the mean.
    only_labels: label indexes to tag with, others over threshold are ignored"""
    wp = window_preds
    result = ModelResult(wp.model_name, wp.pre_model)
    track.results.append(result)
    indexes = np.array(indexes)
    confidence = wp.confidence[indexes]
    over = wp.over[indexes]
    best = np.max(confidence, axis=0)
    ordered = np.sort(best)
    clarity = ordered[-1] - ordered[-2] if len(ordered) > 1 else ordered[-1]

    def ebird_id(i):
        return None if wp.ebird_ids is None else wp.ebird_ids[i]

    for i in range(len(wp.labels)):
        if not np.any(over[:, i]):
            continue
        if only_labels is not None and i not in only_labels:
            continue
        result.add_prediction(
            wp.labels[i],
            float(np.max(confidence[over[:, i], i])),
            ebird_id(i),
            clarity,
            threshold_used=float(np.min(wp.threshold_used[indexes][over[:, i], i])),
        )
    # filtered species are still listed, marked filtered
    filtered_over = wp.filtered_over[indexes]
    not_allowed = wp.filtered | wp.excluded
    for i in sorted(not_allowed):
        if not np.any(filtered_over[:, i]):
            continue
        result.add_prediction(
            wp.labels[i],
            float(np.max(confidence[filtered_over[:, i], i])),
            ebird_id(i),
            clarity,
            threshold_used=float(wp.thresholds[i]),
        )
        result.predictions[-1].filtered = True

    if not any(not p.filtered for p in result.predictions):
        # use best window, never a filtered species
        candidates = [i for i in range(len(wp.labels)) if i not in not_allowed]
        if len(candidates) > 0:
            i = max(candidates, key=lambda i: best[i])
            result.raw_prediction = Prediction(
                wp.labels[i], float(best[i]), ebird_id(i), clarity
            )


def low_freq_allowed(label, ebird_ids=None):
    # a tag a track under LOW_FREQ_MAX can have
    if label in NON_BIRD or label in LOW_FREQ_BIRDS:
        return True
    if isinstance(ebird_ids, str):
        ebird_ids = [ebird_ids]
    return any(e in LOW_FREQ_BIRDS for e in ebird_ids or [])


def filter_low_frequency(tracks, max_freq=LOW_FREQ_MAX):
    """Tracks whose top frequency is under max_freq can only be tagged
    LOW_FREQ_BIRDS or non birds, other tags are marked filtered (they don't
    become generic bird). Run before split_tracks_by_prediction"""
    for t in tracks:
        if t.freq_end >= max_freq:
            continue
        for wp in t.window_predictions:
            wp.low_frequency = True
            wp.prepared = False
        for result in t.results:
            for p in result.predictions:
                if not low_freq_allowed(p.what, p.ebird_id):
                    p.filtered = True
    return tracks


def get_label_runs(window_preds):
    # one run per label per stretch of consecutive windows over threshold
    # returns list of (label index, [window indexes])
    window_preds.prepare()
    labels = window_preds.labels
    over = window_preds.over
    specific = np.array([l != "bird" for l in labels])
    # windows where only the generic bird label is over threshold
    bird_only = np.zeros(len(over), dtype=bool)
    if "bird" in labels:
        bird_only = over[:, labels.index("bird")] & ~np.any(over[:, specific], axis=1)

    runs = []
    bridged = np.zeros(len(over), dtype=bool)
    for label_i, label in enumerate(labels):
        if label == "bird":
            continue
        current = None
        pending = []
        for w in range(len(over)):
            if over[w, label_i]:
                if current is None:
                    current = [w]
                    runs.append((label_i, current))
                else:
                    # bird only windows between windows of this label join the run
                    current.extend(pending)
                    bridged[pending] = True
                    current.append(w)
                pending = []
            elif current is not None and bird_only[w]:
                pending.append(w)
            else:
                current = None
                pending = []

    if "bird" in labels:
        bird_i = labels.index("bird")
        current = None
        for w in range(len(over)):
            if bird_only[w] and not bridged[w]:
                if current is None:
                    current = [w]
                    runs.append((bird_i, current))
                else:
                    current.append(w)
            else:
                current = None
    return runs


def split_tracks_by_prediction(tracks):
    new_tracks = []
    for t in tracks:
        if len(t.window_predictions) == 0:
            new_tracks.append(t)
            continue
        for wp in t.window_predictions:
            wp.prepare()
        # the main (non pre) model decides how the track is split
        driver = next(
            (wp for wp in t.window_predictions if not wp.pre_model),
            t.window_predictions[0],
        )
        times = driver.times
        runs = []
        for label_i, indexes in get_label_runs(driver):
            bounds = (times[indexes[0]][0], times[indexes[-1]][1])
            runs.append((bounds, label_i, indexes))
        # generic bird tracks don't overlap specific tracks
        # i.e. blackbird 0-3 and bird 1.5-6 becomes bird 3-6
        specific_bounds = [b for b, l, _ in runs if driver.labels[l] != "bird"]
        trimmed = []
        for (start, end), label_i, indexes in runs:
            if driver.labels[label_i] == "bird":
                for s_start, s_end in specific_bounds:
                    if s_start <= start < s_end:
                        start = s_end
                    if s_start < end <= s_end:
                        end = s_start
                if end <= start:
                    continue
            trimmed.append(((start, end), label_i, indexes))
        # labels whose runs share the same start and end become one track
        by_bounds = {}
        for bounds, label_i, indexes in trimmed:
            by_bounds.setdefault(bounds, []).append((label_i, indexes))

        if len(by_bounds) == 0:
            # nothing over threshold, keep whole track with its best window
            sub = t.copy()
            sub.track_id = t.track_id
            for wp in t.window_predictions:
                add_window_result(sub, wp, list(range(len(wp.times))))
            new_tracks.append(sub)
            continue

        logging.debug(
            "Track %s-%s by prediction %s",
            t.start,
            t.end,
            [
                (round(b[0], 1), round(b[1], 1), [driver.labels[r[0]] for r in runs])
                for b, runs in by_bounds.items()
            ],
        )
        for (start, end), runs in sorted(by_bounds.items()):
            sub = t.copy()
            sub.start = start
            sub.end = end
            sub.track_id = t.track_id
            run_windows = sorted(set(w for _, indexes in runs for w in indexes))
            for wp in t.window_predictions:
                if wp is driver:
                    # each label's confidence is its best window in its run
                    add_window_result(
                        sub, wp, run_windows, only_labels=[r[0] for r in runs]
                    )
                else:
                    add_window_result(sub, wp, wp.windows_in(start, end))
            new_tracks.append(sub)
    return new_tracks


def main_result(track):
    # the main (non pre) model's result
    results = [r for r in track.results if not r.pre_model] or track.results
    return results[0] if len(results) > 0 else None


def track_tags(track):
    # the main (non pre) model's unfiltered tags, None if it has none
    result = main_result(track)
    if result is None:
        return None
    tags = frozenset(p.what for p in result.predictions if not p.filtered)
    return tags if len(tags) > 0 else None


def merged_entry(track):
    # a track joined by merge_close_tracks, as saved in the metadata
    entry = track.bounds_meta()
    result = main_result(track)
    entry["predictions"] = [
        {"tag": p.what, "confidence": p.confidence}
        for p in (result.predictions if result is not None else [])
        if not p.filtered
    ]
    return entry


def merge_results(track, other):
    """Merges other's model results into track's, per model each tag keeps
    its best confidence"""
    for other_result in other.results:
        result = next(
            (
                r
                for r in track.results
                if r.model == other_result.model
                and r.pre_model == other_result.pre_model
            ),
            None,
        )
        if result is None:
            track.results.append(other_result)
            continue
        by_tag = {(p.what, p.filtered): p for p in result.predictions}
        for p in other_result.predictions:
            existing = by_tag.get((p.what, p.filtered))
            if existing is None:
                result.predictions.append(p)
                by_tag[(p.what, p.filtered)] = p
            elif p.confidence > existing.confidence:
                existing.confidence = p.confidence
                existing.clarity = p.clarity
                existing.threshold_used = p.threshold_used
        if any(not p.filtered for p in result.predictions):
            result.raw_prediction = None
        elif other_result.raw_prediction is not None and (
            result.raw_prediction is None
            or other_result.raw_prediction.confidence
            > result.raw_prediction.confidence
        ):
            result.raw_prediction = other_result.raw_prediction


def split_by_tag(track):
    """One track per tag of the main model, so each tag merges on its own.
    The other models' results (pre model) are copied to each"""
    tags = track_tags(track)
    if tags is None or len(tags) == 1:
        return [track]
    result = main_result(track)
    tracks = []
    for tag in sorted(tags):
        t = track.copy()
        t.track_id = track.track_id
        t.merged = copy.deepcopy(track.merged)
        for r in track.results:
            r_copy = copy.deepcopy(r)
            if r is result:
                r_copy.predictions = [
                    p for p in r_copy.predictions if p.what == tag or p.filtered
                ]
            t.results.append(r_copy)
        tracks.append(t)
    return tracks


def combine_merged(track, other):
    """track's merged list with other's, entries of the same time keep both
    tags. Call before other is merged into track (needs their bounds)"""
    if len(track.merged) == 0 and len(other.merged) == 0:
        return []
    entries = (track.merged or [merged_entry(track)]) + (
        other.merged or [merged_entry(other)]
    )
    combined = {}
    for entry in entries:
        key = (entry["begin_s"], entry["end_s"])
        existing = combined.get(key)
        if existing is None:
            combined[key] = copy.deepcopy(entry)
            continue
        existing["freq_start"] = min(existing["freq_start"], entry["freq_start"])
        existing["freq_end"] = max(existing["freq_end"], entry["freq_end"])
        by_tag = {p["tag"]: p for p in existing["predictions"]}
        for p in entry["predictions"]:
            if p["tag"] not in by_tag:
                existing["predictions"].append(dict(p))
            elif p["confidence"] > by_tag[p["tag"]]["confidence"]:
                by_tag[p["tag"]]["confidence"] = p["confidence"]
    return sorted(combined.values(), key=lambda e: (e["begin_s"], e["end_s"]))


def group_same_bounds(tracks):
    # tracks with the same start and end become one track with all their tags
    grouped = []
    by_bounds = {}
    for t in tracks:
        if track_tags(t) is None:
            grouped.append(t)
            continue
        first = by_bounds.get((t.start, t.end))
        if first is None:
            by_bounds[(t.start, t.end)] = t
            grouped.append(t)
            continue
        first.merged = combine_merged(first, t)
        first.merge(t)
        merge_results(first, t)
    return grouped


def merge_close_tracks(tracks, max_gap=1.0):
    """Merges tracks with the same tag that are within max_gap seconds of
    each other (or overlap). Tracks with several tags are split into one per
    tag first, so 0-3 chaffinch + blackbird and 3-6 chaffinch + morepork
    become chaffinch 0-6, blackbird 0-3 and morepork 3-6. Tracks left with
    the same start and end are put back together with all their tags.
    Tracks without tags are left alone"""
    if max_gap is None or max_gap < 0:
        return tracks
    single = [s for t in tracks for s in split_by_tag(t)]
    merged = []
    current = {}
    for t in sorted(single, key=lambda t: t.start):
        tags = track_tags(t)
        if tags is None:
            merged.append(t)
            continue
        last = current.get(tags)
        if last is not None and t.start - last.end <= max_gap:
            logging.debug(
                "Merging %s tracks %s-%s and %s-%s",
                sorted(tags),
                last.start,
                last.end,
                t.start,
                t.end,
            )
            if len(last.merged) == 0:
                last.merged.append(merged_entry(last))
            last.merged.extend(t.merged if len(t.merged) > 0 else [merged_entry(t)])
            last.merge(t)
            merge_results(last, t)
            continue
        current[tags] = t
        merged.append(t)
    return group_same_bounds(merged)


# sure prediction from master model
# sure prediction from pre model
# unsure prediction from master model
# unsure prediction from pre model
def get_master_tag(track):
    pre_model = None
    other_model = []
    raw_preds = []
    for model_result in track.results:
        if model_result.pre_model:
            pre_model = model_result
            continue
        for p in model_result.predictions:
            if p.filtered:
                continue
            other_model.append((p, model_result.model))
        if model_result.raw_prediction is not None:
            raw_preds.append((model_result.raw_prediction, model_result.model))
    # if other model is sure choose this first
    first_specific = None
    if len(other_model) > 0:
        ordered = sorted(
            other_model,
            key=lambda prediction: (prediction[0].confidence),
            reverse=True,
        )

        first_specific = None
        for p in ordered:
            if p[0].what == "bird":
                continue
            first_specific = p
            break
        if first_specific is None:
            first_specific = ordered[0]

    pre_pred = None
    if pre_model is not None:
        if len(pre_model.predictions) > 0:
            pre_prediction = pre_model.predictions[0]
            if not pre_prediction.filtered:
                pre_pred = (pre_prediction, pre_model.model)
                # return pre_prediction, pre_model.model, False

    if first_specific is None and pre_pred is not None:
        return *pre_pred, False
    # choose noise over morepork
    if first_specific is not None and pre_pred is not None:
        is_morepork = first_specific[0].what == "morepork"
        is_noise = pre_pred[0].what in ["human", "noise"]
        if is_morepork and is_noise:
            logging.debug(
                "Overiding more pork because pre is noise/human %s %s",
                pre_pred[0].what,
                pre_pred[0].confidence,
            )
            return *pre_pred, False
        return *first_specific, False
    elif first_specific is not None:
        return *first_specific, False

    # should we set raw prediction as master tag...
    if len(raw_preds) > 0:
        ordered = sorted(
            raw_preds,
            key=lambda raw_pred: raw_pred[0].confidence,
            reverse=True,
        )
        return *ordered[0], True
    elif pre_model is not None and pre_model.raw_prediction is not None:
        return pre_model.raw_prediction, pre_model.model, True
    return None


def signal_noise(frames, sr, hop_length=281):
    # frames = frames[:sr]
    n_fft = 2048
    # frames = frames[: sr * 3]
    spectogram = np.abs(librosa.stft(frames, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lower_bin = None
    upper_bin = 0
    freq_range = 100
    height = 0

    for i, f in enumerate(freqs):
        if f > 100 and lower_bin is None:
            lower_bin = i - 1
        if f > 20000:
            upper_bin = i
            break
        if f > freq_range and height == 0:
            height = i + 1
    spectogram[:lower_bin, :] = 0
    spectogram[upper_bin:, :] = 0

    a_max = np.amax(spectogram)
    spectogram = spectogram / a_max
    row_medians = np.median(spectogram, axis=1)
    column_medians = np.median(spectogram, axis=0)
    rows, columns = spectogram.shape

    column_medians = column_medians[np.newaxis, :]
    row_medians = row_medians[:, np.newaxis]
    row_medians = np.repeat(row_medians, columns, axis=1)
    column_medians = np.repeat(column_medians, rows, axis=0)

    signal = (spectogram > 2 * column_medians) & (spectogram > 3 * row_medians)

    signal = signal.astype(np.uint8)
    kernel = np.ones((4, 4), np.uint8)
    signal = cv2.morphologyEx(signal, cv2.MORPH_OPEN, kernel)

    width = SIGNAL_WIDTH * sr / hop_length
    width = int(width)

    signal = cv2.dilate(signal, np.ones((height, width), np.uint8))
    signal = cv2.erode(signal, np.ones((height // 10, width), np.uint8))

    components, small_mask, stats, _ = cv2.connectedComponentsWithStats(signal)
    stats = stats[1:]
    stats = sorted(stats, key=lambda stat: stat[0])
    min_width = 0.65 * width
    min_height = height - height // 10
    stats = [s for s in stats if s[2] > min_width and s[3] > min_height]

    i = 0
    # indicator_vector = np.uint8(indicator_vector)
    s_start = -1
    signals = []

    bins = len(freqs)
    for s in stats:
        max_freq = min(len(freqs) - 1, s[1] + s[3])
        freq_range = (freqs[s[1]], freqs[max_freq])
        start = s[0] * 281 / sr
        end = (s[0] + s[2]) * 281 / sr
        signals.append(Signal(start, end, freq_range[0], freq_range[1]))

    return signals


def segment_overlap(first, second):
    return (
        (first[1] - first[0])
        + (second[1] - second[0])
        - (max(first[1], second[1]) - min(first[0], second[0]))
    )


def mel_freq(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


# an attempt at getting frequency based tracks
# try and merge signals that are close together in time and frequency


def merge_signals(signals):
    unique_signals = []
    to_delete = []
    something_merged = False
    i = 0

    signals = sorted(signals, key=lambda s: s.mel_freq_end, reverse=True)
    signals = sorted(signals, key=lambda s: s.start)
    overlap_seconds = 1.5

    for s in signals:
        if s in to_delete:
            continue
        merged = False
        for u_i, u in enumerate(signals):
            if u in to_delete:
                continue
            if u == s:
                continue
            in_freq = u.mel_freq_end < 1500 and s.mel_freq_end < 1500
            in_freq = in_freq or u.mel_freq_end > 1500 and s.mel_freq_end > 1500
            # ensure both are either below 1500 or abov
            if not in_freq:
                continue
            overlap = s.time_overlap(u)
            if s.mel_freq_start > 1000 and u.mel_freq_start > 1000:
                freq_overlap = 0.1
                freq_overlap_time = 0.5
            else:
                freq_overlap = 0.5
                freq_overlap_time = 0.75
            if s.start > u.end:
                time_diff = s.start - u.end
            else:
                time_diff = u.start - s.end
            mel_overlap = s.mel_freq_overlap(u)
            if (
                overlap > u.length * 0.75 or overlap > overlap_seconds
            ) and mel_overlap > -20:
                s.merge(u)
                merged = True

                break
            elif overlap > 0 and mel_overlap > u.mel_freq_range * freq_overlap_time:
                # time overlaps at all with more freq overlap
                s.merge(u)
                merged = True

                break

            elif mel_overlap > u.mel_freq_range * freq_overlap_time and time_diff <= 2:
                if u.mel_freq_end > s.mel_freq_range:
                    range_overlap = s.mel_freq_range / u.mel_freq_range
                else:
                    range_overlap = u.mel_freq_range / s.mel_freq_range
                if range_overlap < 0.75:
                    continue
                # freq range similar
                s.merge(u)
                merged = True

                break

        if merged:
            something_merged = True
            to_delete.append(u)

    for s in to_delete:
        signals.remove(s)

    return signals, something_merged


def get_tracks_from_signals(signals, end, split_long_tracks=False):
    # probably a much more efficient way of doing this
    # just keep merging until there are no more valid merges
    merged = True
    min_mel_range = 50
    max_length = 6
    while merged:
        signals, merged = merge_signals(signals)

    to_delete = []
    min_length_base = 0.35
    min_track_length = 0.7
    overlap_seconds = 1.5

    for s in signals:
        if s in to_delete:
            continue
        if s.length < min_length_base:
            to_delete.append(s)
            continue

        s.enlarge(1.4, min_track_length=min_track_length)
        s.end = min(end, s.end)

        for s2 in signals:
            if s2 in to_delete:
                continue
            if s == s2:
                continue

            overlap = s.time_overlap(s2)
            mel_overlap = s.freq_overlap(s2)
            min_length = min(s.length, s2.length)
            # 2200 chosen on testing some files may be too leniant
            # was also filtering by  and abs(mel_overlap) < 2200:
            if overlap > 0.7 * min_length or overlap > overlap_seconds:
                s.merge(s2)
                to_delete.append(s2)

    for s in to_delete:
        signals.remove(s)
    to_delete = []
    for s in signals:
        # doing earlier now
        # s.enlarge(1.4, min_track_length=min_track_length)
        # s.end = min(end, s.end)
        if s.mel_freq_range < min_mel_range:
            to_delete.append(s)
    for s in to_delete:
        signals.remove(s)

    if not split_long_tracks:
        return signals
    final_signals = []
    for s in signals:
        if s.length > max_length:
            splits = math.ceil(s.length / max_length)
            length = s.length / splits
            start = s.start
            for _ in range(splits):
                new_signal = s.copy()
                new_signal.start = start
                new_signal.end = start + length
                final_signals.append(new_signal)
                start = new_signal.end
        else:
            final_signals.append(s)

    return final_signals


class Prediction:
    def __init__(
        self,
        what,
        confidence,
        ebird_id,
        clarity,
        threshold_used=None,
        normalize_confidence=False,
    ):
        self.what = what
        if normalize_confidence:
            self.confidence = round(100 * confidence)
        else:
            self.confidence = confidence
        self.ebird_id = ebird_id
        self.filtered = False
        self.clarity = clarity
        self.threshold_used = threshold_used

    def get_meta(self):
        meta = {}
        meta["tag"] = self.what
        meta["confidence"] = self.confidence
        meta["filtered"] = self.filtered
        meta["ebird_id"] = self.ebird_id
        meta["clarity"] = self.clarity
        meta["threshold_used"] = self.threshold_used

        return meta


class ModelResult:
    def __init__(self, model, pre_model):
        self.model = model
        self.pre_model = pre_model
        self.raw_prediction = None
        # self.raw_tag = None
        # self.raw_confidence = None
        self.predictions = []

    def add_prediction(
        self,
        what,
        confidence,
        ebird_ids,
        clarity,
        threshold_used,
        normalize_confidence=False,
    ):
        eid = ebird_ids
        if ebird_ids is not None and len(ebird_ids) == 0:
            eid = None
        p = Prediction(
            what, confidence, eid, clarity, threshold_used, normalize_confidence
        )
        self.predictions.append(p)

    def get_meta(self):
        meta = {}
        meta["model"] = self.model
        meta["pre_model"] = self.pre_model

        meta["predictions"] = [p.get_meta() for p in self.predictions]
        if self.raw_prediction is not None:
            meta["raw_prediction"] = self.raw_prediction.get_meta()

        # meta["filtered_species"] = self.filtered_labels
        # meta["species"] = self.labels
        # meta["likelihood"] = self.confidences
        # # used when no actual tag
        # if self.raw_tag is not None:
        #     meta["raw_tag"] = self.raw_tag
        #     meta["raw_confidence"] = self.raw_confidence
        #     meta["raw_ebird_ids"] = self.ebird_ids
        # else:
        #     meta["ebird_ids"] = self.ebird_ids

        return meta


class Signal:
    def __init__(self, start, end, freq_start, freq_end):
        self.start = start
        self.end = end
        self.freq_start = freq_start
        self.freq_end = freq_end

        self.mel_freq_start = mel_freq(freq_start)
        self.mel_freq_end = mel_freq(freq_end)
        self.results = []
        self.master_tag = None
        self.master_model = None
        self.master_below_thresh = True
        self.track_id = None
        # per window predictions, only kept when splitting tracks by prediction
        self.window_predictions = []
        # bounds of the tracks merge_close_tracks joined to make this one
        self.merged = []
        # self.model = None
        # self.labels = None
        # self.confidences = None
        # self.raw_tag = None
        # self.raw_confidence = None

    def set_master_tag(self):
        master_tag = get_master_tag(self)
        if master_tag is None:
            return
        master_tag, model, below_thresh = master_tag
        self.master_tag = master_tag
        self.master_model = model
        self.master_below_thresh = below_thresh

    def to_array(self, decimals=1):
        a = [self.start, self.end, self.freq_start, self.freq_end]
        if decimals is not None:
            a = list(
                np.round(
                    np.array(a),
                    decimals,
                )
            )
        return a

    def copy(self):
        return Signal(self.start, self.end, self.freq_start, self.freq_end)

    def time_overlap(self, other):
        return segment_overlap(
            (self.start, self.end),
            (other.start, other.end),
        )

    def mel_freq_overlap(self, other):
        return segment_overlap(
            (self.mel_freq_start, self.mel_freq_end),
            (other.mel_freq_start, other.mel_freq_end),
        )

    def freq_overlap(self, other):
        return segment_overlap(
            (self.freq_start, self.freq_end),
            (other.freq_start, other.freq_end),
        )

    @property
    def mel_freq_range(self):
        return self.mel_freq_end - self.mel_freq_start

    @property
    def freq_range(self):
        return self.freq_end - self.freq_start

    @property
    def length(self):
        return self.end - self.start

    def enlarge(self, scale, min_track_length, max_enlarge=1):
        new_length = self.length * scale
        if new_length < min_track_length:
            new_length = min_track_length

        extra_length = new_length - self.length
        extra_length = min(max_enlarge, extra_length)
        extension = extra_length / 2
        self.start = self.start - extension
        self.end = self.end + extension
        self.start = max(self.start, 0)

        # also enlarge freq
        new_length = (self.freq_end - self.freq_start) * scale
        extension = (new_length - (self.freq_end - self.freq_start)) / 2
        self.freq_start = self.freq_start - extension
        self.freq_end = int(self.freq_end + extension)
        self.freq_start = int(max(self.freq_start, 0))

        self.mel_freq_start = mel_freq(self.freq_start)
        self.mel_freq_end = mel_freq(self.freq_end)

    def merge(self, other):
        self.start = min(self.start, other.start)
        self.end = max(self.end, other.end)
        self.freq_start = min(self.freq_start, other.freq_start)
        self.freq_end = max(self.freq_end, other.freq_end)
        self.mel_freq_start = mel_freq(self.freq_start)
        self.mel_freq_end = mel_freq(self.freq_end)

    def __str__(self):
        return f"Signal: {self.start}-{self.end} f: {self.freq_start}-{self.freq_end}"

    def bounds_meta(self):
        return {
            "begin_s": self.start,
            "end_s": self.end,
            "freq_start": self.freq_start,
            "freq_end": self.freq_end,
        }

    def get_meta(self):
        meta = self.bounds_meta()
        if len(self.merged) > 0:
            meta["merged"] = self.merged
        if self.master_tag is not None:
            meta["master_tag"] = {
                "below_thresh": self.master_below_thresh,
                "prediction": self.master_tag.get_meta(),
                "model": self.master_model,
            }
        meta["model_results"] = [r.get_meta() for r in self.results]
        if self.track_id is not None:
            meta["track_id"] = self.track_id
        return meta


from scipy.signal import butter, sosfilt, sosfreqz, freqs


def butter_bandpass(lowcut, highcut, fs, order=2):
    nyq = 0.5 * fs
    btype = "lowpass"
    freqs = []
    if lowcut > 0:
        btype = "bandpass"
        low = lowcut / nyq
        freqs.append(low)
    high = highcut / nyq
    freqs.append(high)
    sos = butter(order, freqs, analog=False, btype=btype, output="sos")
    return sos


def butter_bandpass_filter(data, lowcut, highcut, fs, order=2):
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    filtered = sosfilt(sos, data)
    return filtered
