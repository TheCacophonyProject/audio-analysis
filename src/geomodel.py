"""Filters species by location and time of year with the BirdNET+ Geomodel
(https://github.com/birdnet-team/geomodel, model and labels Apache 2.0).

The model takes [latitude, longitude, week] (week 1-48, four per month) and
scores each of its labels for how often the species is encountered there,
0.1 being about 0.3% of eBird checklists. Its labels are BirdNET ids with
scientific and common names, ebird_taxonomy_v2024.csv maps them to the eBird
codes our models use.
"""

import csv
import logging
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

TAXONOMY_FILE = Path(__file__).resolve().parent / "ebird_taxonomy_v2024.csv"

# lower thresholds for species the geomodel under scores, keyed by eBird code.
# Morepork calls at night so it is rarely on eBird checklists
SPECIES_THRESHOLDS = {"morepo2": 0.05}

# eBird species the geomodel scores under another (BirdNET's) scientific name
# eBird scientific name: BirdNET label scientific name
SCIENTIFIC_ALIASES = {
    # BirdNET still lumps Australasian Swamphen into Purple Swamphen
    "Porphyrio melanotus": "Porphyrio porphyrio",
}

WEEKS = 48

# places the geomodel's species are wrong for, recordings there are filtered
# with the ebird species files instead. name: (min lat, max lat, min lng, max lng)
SKIP_AREAS = {
    # eBird's Norfolk Island (NF) bounds, padded to take in Phillip Island
    "Norfolk Island": (-29.2, -28.95, 167.85, 168.05),
}


def skipped_area(lat, lng):
    # name of the SKIP_AREAS area lat, lng is in, None if none
    if lat is None or lng is None:
        return None
    for name, (min_lat, max_lat, min_lng, max_lng) in SKIP_AREAS.items():
        if min_lat <= lat <= max_lat and min_lng <= lng <= max_lng:
            return name
    return None


def date_week(date):
    # weeks 1-48, four per month: days 1-7, 8-14, 15-21, 22-end
    return (date.month - 1) * 4 + min((date.day - 1) // 7, 3) + 1


def recording_week(rec_metadata):
    """Geomodel week of the recording, None if it has no date. The date is
    UTC, it is shifted by the longitude to roughly local time so recordings
    near midnight get the right day"""
    rec_time = rec_metadata.get("recordingDateTime")
    if not rec_time:
        return None
    try:
        when = datetime.fromisoformat(rec_time.replace("Z", "+00:00"))
    except ValueError:
        logging.warning("Could not parse recording date %s", rec_time)
        return None
    if when.tzinfo is not None:
        when = when.astimezone(timezone.utc)
        lng = (rec_metadata.get("location") or {}).get("lng")
        if lng is not None:
            when = when + timedelta(hours=lng / 15)
    return date_week(when)


def labels_path(model_path):
    # BirdNET+_Geomodel_V4.0_Global_17K_FP16.tflite ->
    # BirdNET+_Geomodel_V4.0_Global_17K_Labels.txt
    model_path = Path(model_path)
    base = re.sub(r"(_FP16|_FP32|_INT8)?\.tflite$", "", model_path.name)
    return model_path.parent / f"{base}_Labels.txt"


def load_interpreter(model_path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter


class EbirdTaxonomy:
    def __init__(self, path=TAXONOMY_FILE):
        # eBird code -> its species code (subspecies and forms report as one)
        self.species_of = {}
        self.species_by_scientific = {}
        self.species_by_common = {}
        rows = []
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rows.append(row)
                if row["CATEGORY"] == "species":
                    code = row["SPECIES_CODE"]
                    self.species_of[code] = code
                    self.species_by_scientific[row["SCI_NAME"]] = code
                    self.species_by_common[row["PRIMARY_COM_NAME"].lower()] = code
        for row in rows:
            code = row["SPECIES_CODE"]
            if code in self.species_of:
                continue
            species = row["REPORT_AS"]
            if not species:
                # binomial of e.g. "Acanthis flammea flammea/rostrata"
                binomial = " ".join(row["SCI_NAME"].split()[:2])
                species = self.species_by_scientific.get(binomial)
            if species:
                self.species_of[code] = species


class GeoModel:
    def __init__(self, model_path, threshold=0.1, taxonomy_file=TAXONOMY_FILE):
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.taxonomy = EbirdTaxonomy(taxonomy_file)
        with open(labels_path(model_path), encoding="utf-8") as f:
            self.labels = [line.rstrip("\n").split("\t") for line in f if line.strip()]
        self.label_indexes = self.map_labels()
        logging.info(
            "Loaded geomodel %s, %s labels, %s matched to eBird species",
            self.model_path.name,
            len(self.labels),
            len(self.label_indexes),
        )
        self.interpreter = load_interpreter(model_path)
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        # the service classifies on several threads, the interpreter isn't safe
        self.lock = threading.Lock()
        self.cache = {}

    def map_labels(self):
        # eBird species code -> geomodel output indexes
        taxonomy = self.taxonomy
        by_scientific = {}
        indexes = {}
        for i, label in enumerate(self.labels):
            _, scientific, common = (label + ["", ""])[:3]
            by_scientific.setdefault(scientific, []).append(i)
            code = taxonomy.species_by_scientific.get(scientific)
            if code is None:
                code = taxonomy.species_by_common.get(common.lower())
            if code is not None:
                indexes.setdefault(code, []).append(i)
        for ebird_scientific, birdnet_scientific in SCIENTIFIC_ALIASES.items():
            code = taxonomy.species_by_scientific.get(ebird_scientific)
            if code is not None and birdnet_scientific in by_scientific:
                indexes.setdefault(code, []).extend(by_scientific[birdnet_scientific])
        return indexes

    def predict(self, lat, lng, week):
        x = np.array([[lat, lng, week]], dtype=self.input["dtype"])
        self.interpreter.resize_tensor_input(self.input["index"], [1, 3])
        self.interpreter.allocate_tensors()
        self.interpreter.set_tensor(self.input["index"], x)
        self.interpreter.invoke()
        return np.array(self.interpreter.get_tensor(self.output["index"])[0])

    def scores(self, lat, lng, week=None):
        """Scores of every label, week None for the whole year (best week)"""
        key = (round(lat, 3), round(lng, 3), week)
        with self.lock:
            if key not in self.cache:
                weeks = [week] if week is not None else range(1, WEEKS + 1)
                self.cache[key] = np.max(
                    [self.predict(lat, lng, w) for w in weeks], axis=0
                )
            return self.cache[key]

    def allowed_species(self, lat, lng, week=None):
        return AllowedSpecies(self, self.scores(lat, lng, week))


class AllowedSpecies:
    """The species the geomodel expects at a place and time"""

    def __init__(self, geo_model, scores):
        self.geo_model = geo_model
        self.scores = scores

    def threshold(self, code, species):
        thresholds = SPECIES_THRESHOLDS
        return thresholds.get(code, thresholds.get(species, self.geo_model.threshold))

    def allows(self, ebird_ids):
        """True if any of these eBird codes is expected here. Codes the
        geomodel can't score (not in its labels) are allowed, there is no
        reason to filter them"""
        if isinstance(ebird_ids, str):
            ebird_ids = [ebird_ids]
        scored = False
        for code in ebird_ids:
            species = self.geo_model.taxonomy.species_of.get(code, code)
            indexes = self.geo_model.label_indexes.get(species)
            if indexes is None:
                continue
            scored = True
            if np.max(self.scores[indexes]) >= self.threshold(code, species):
                return True
        return not scored

    def __contains__(self, code):
        return self.allows([code])

    def expected(self):
        # eBird species codes over threshold
        return sorted(
            code
            for code, indexes in self.geo_model.label_indexes.items()
            if np.max(self.scores[indexes]) >= self.threshold(code, code)
        )

    def __repr__(self):
        return f"AllowedSpecies({len(self.expected())} species expected)"
