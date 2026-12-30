import logging
from pathlib import Path
import tensorflow as tf
import json


class Model:
    def __init__(self, file):
        self.model_path = Path(file)
        self.meta = None
        self.magv2 = True
        self.pre_model = False
        self.load_model()

    def load_model_meta(self):
        if self.model_path.is_file():
            meta_file = self.model_path.parent / "metadata.txt"
        else:
            meta_file = self.model_path / "metadata.txt"
        with open(meta_file, "r") as f:
            self.meta = json.load(f)

        self.pre_model = self.meta.get("pre_model", False)
        self.magv2 = self.meta.get("magv2", True)

    def load_model(self):
        logging.info("Loading model %s", self.model_path)
        if self.meta is None:
            self.load_model_meta()
        self._load_model()
        self.check_labels()

    def check_labels(self):
        # labels must name each model output, freezemodel.py makes them from
        # ebird_labels; training metadata has every training label instead
        labels = self.meta.get("labels")
        outputs = self.model.output_shape[-1]
        if labels is not None and len(labels) != outputs:
            raise ValueError(
                f"{self.model_path} has {outputs} outputs but its metadata has "
                f"{len(labels)} labels, run freezemodel.py on it first so labels "
                "match the model outputs"
            )

    def _load_model(self):
        try:
            # raw audio in, the model makes its own mel
            if self.meta.get("mel_in_model", False):
                self.model = self.load_raw_audio_model()
                return
            if self.magv2:
                from magtransformv2 import MagTransform
            else:
                from magtransform import MagTransform

            self.model = tf.keras.models.load_model(
                str(self.model_path),
            )

        except Exception as e:
            logging.info("Could not load model", exc_info=True)
            raise e

    def load_raw_audio_model(self):
        from mellayers import CUSTOM_OBJECTS

        if self.meta.get("pcen", False):
            raise ValueError(f"{self.model_path} uses PCEN, which isn't supported")
        logging.info("Loading %s, raw audio input", self.model_path)
        # keras uses a registered class (MagTransform has the same name)
        # before load_model's custom_objects, so register these while
        # loading and put the old ones back after
        registered = tf.keras.utils.get_custom_objects()
        saved = {k: registered[k] for k in CUSTOM_OBJECTS if k in registered}
        registered.update(CUSTOM_OBJECTS)
        try:
            return tf.keras.models.load_model(str(self.model_path), compile=False)
        finally:
            for k in CUSTOM_OBJECTS:
                registered.pop(k, None)
            registered.update(saved)
