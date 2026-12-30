#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (C) 2019 Chris Blackbourn

import sys
import time

from identify_tracks import (
    classify,
    get_max_chirps,
    NON_BIRD,
    segment_overlap,
    split_tracks_by_prediction,
    merge_close_tracks,
    filter_low_frequency,
)
import math
from pathlib import Path
import argparse
import functools
import json
import logging
import numpy as np
from model import Model
from logs import init_logging

# data files live next to this script, find them wherever it is run from
SRC_DIR = Path(__file__).resolve().parent


def calc_cacophony_index(tracks, length):
    version = "1.0"
    bird_percent = 0
    bird_until = -1
    period_length = 20
    bins = math.ceil(length / period_length)
    # some recordings are 61 seconds just make last bin size slightly bigger
    last_bin_size = length - period_length * (bins - 1)
    last_bin = None
    if bins > 1 and last_bin_size < 2:
        bins -= 1
        last_bin = length
    percents = []
    for i in range(bins):
        percents.append(
            {
                "begin_s": i * period_length,
                "end_s": min(length, (i + 1) * period_length),
                "index_percent": 0,
            }
        )
    if last_bin is not None:
        percents[-1]["end_s"] = last_bin
    period = 0
    period_length = 20
    if len(percents) > 0:
        period_length = percents[period]["end_s"] - percents[period]["begin_s"]
    period_end = period_length
    for track in tracks:
        # bird started in existing span
        if bird_until >= track.start and bird_until < track.end:
            new_span = (bird_until, track.end)
        # bird started after current span
        elif bird_until < track.end:
            new_span = (track.start, track.end)
        else:
            continue
        if new_span[1] > period_end:
            while new_span[1] > period_end:
                if new_span[0] < period_end:
                    bird_percent += period_end - new_span[0]
                    new_span = (period_end, new_span[1])
                    # bird_percent = min(period_length, new_span[1] - period_end)
                percents[period]["index_percent"] = round(
                    100 * bird_percent / period_length, 1
                )

                bird_percent = 0
                period += 1
                period = min(period, bins - 1)
                period_length = percents[period]["end_s"] - percents[period]["begin_s"]
                period_end += period_length
        # else:
        bird_percent += new_span[1] - new_span[0]
        # bird_until = new_span[1]
        bird_until = new_span[1]
        period = min(len(percents) - 1, int(bird_until / period_length))
        period = min(period, bins - 1)
        period_length = percents[period]["end_s"] - percents[period]["begin_s"]
    if period < len(percents):
        percents[period]["index_percent"] = round(100 * bird_percent / period_length, 1)

    return percents, version


def filter_tracks(tracks):
    filtered = [
        t
        for t in tracks
        if t.master_tag is not None and t.master_tag.what not in NON_BIRD
    ]
    return filtered


def get_chirps(tracks, bird_labels, signals):
    sorted_tracks = []
    for t in tracks:
        if t.master_tag is not None and t.master_tag.what in bird_labels:
            sorted_tracks.append(t)
    sorted_tracks = sorted(
        sorted_tracks,
        key=lambda track: track.start,
    )
    last_end = 0
    track_index = 0
    chirps = 0
    # overlapping signals with bird tracks
    for t in sorted_tracks:
        start = t.start
        end = t.end
        if start < last_end:
            start = last_end
            end = max(start, end)
        i = 0
        while i < len(signals):
            s = signals[i]
            if (
                segment_overlap((start, end), (s.start, s.end)) > 0
                and t.mel_freq_overlap(s) > -200
            ):
                chirps += 1
                # dont want to count twice
                del signals[i]
            elif s.start > end:
                break
            else:
                i += 1
        last_end = t.end
    return chirps


def species_identify(
    file_name,
    bird_models,
    analyse_tracks,
    geo_model=None,
    split_long_tracks=False,
    tracks_by_prediction=True,
    merge_gap=1.0,
):
    labels = []
    result = {}
    meta_file = Path(file_name).with_suffix(".txt")
    meta_data = None
    region_code = None
    if meta_file.exists():
        with meta_file.open("r") as f:
            meta_data = json.load(f)

    if bird_models is not None:
        classify_res = classify(
            file_name,
            bird_models,
            analyse_tracks,
            meta_data,
            split_long_tracks=split_long_tracks,
            tracks_by_prediction=tracks_by_prediction,
        )
        if classify_res is not None:

            tracks, length, signals, raw_length, bird_labels = classify_res

            if meta_data is not None:
                filter_by_location(meta_data, tracks, geo_model)
            # only some birds call this low
            filter_low_frequency(tracks)
            if tracks_by_prediction:
                # after location filtering so filtered species don't make tracks
                tracks = split_tracks_by_prediction(tracks)
                # join tracks of the same tags that are close together
                tracks = merge_close_tracks(tracks, merge_gap)

            for t in tracks:
                t.set_master_tag()
            rec_signals = [s.to_array() for s in signals]
            chirps = get_chirps(tracks, bird_labels, signals)
            cacophony_index, version = calc_cacophony_index(
                filter_tracks(tracks), length
            )
            labels.extend([track.get_meta() for track in tracks])

            if not analyse_tracks:
                max_chirps = get_max_chirps(length)
                version = "2.0"
                chirp_index = 0 if max_chirps == 0 else round(100 * chirps / max_chirps)
                if region_code is not None:
                    result["region_code"] = region_code
                result["duration"] = raw_length
                result["cacophony_index"] = cacophony_index
                result["cacophony_index_version"] = version
                result["chirps"] = {
                    "chirps": chirps,
                    "max_chirps": max_chirps,
                    "chirp_index": chirp_index,
                    "signals": rec_signals,
                }
    result["non_bird_tags"] = NON_BIRD
    result["species_identify"] = labels
    result["species_identify_version"] = "2025-12-29"
    return result


def filter_by_location(meta_data, tracks, geo_model=None):
    if geo_model is not None:
        observed_species, region_code = species_by_geomodel(meta_data, geo_model)
    else:
        observed_species, region_code = species_by_location(meta_data)
    if region_code is not None:
        logging.debug(
            "Matching to region code %s species list %s",
            region_code,
            observed_species,
        )
        filter_window_predictions(tracks, observed_species)
        for track in tracks:
            for model_result in track.results:
                if len(model_result.predictions) == 0:
                    continue
                filtered_bird = False

                accepted_predictions = []
                predictions = model_result.predictions
                if model_result.raw_prediction is not None:
                    predictions = [prediction.raw_prediction]
                for prediction in predictions:
                    if prediction.ebird_id is None or species_allowed(
                        observed_species, prediction.ebird_id
                    ):
                        accepted_predictions.append(prediction)
                    else:
                        filtered_bird = True
                        prediction.filtered = True
                        logging.info(
                            "Region filtering %s ebird %s",
                            prediction.what,
                            prediction.ebird_id,
                        )
                if filtered_bird:
                    has_generic_bird = any(
                        [p for p in model_result.predictions if p.what == "bird"]
                    )
                    if not has_generic_bird:
                        logging.info(
                            "Adding bird as specific bird labels were filtered"
                        )
                        confidence = max(
                            [
                                p.confidence
                                for p in model_result.predictions
                                if p.filtered
                            ]
                        )
                        threshold_used = max(
                            [
                                p.threshold_used
                                for p in model_result.predictions
                                if p.threshold_used
                            ]
                        )
                        clarity = max(
                            [p.clarity for p in model_result.predictions if p.clarity]
                        )
                        model_result.add_prediction(
                            "bird",
                            confidence,
                            None,
                            clarity,
                            threshold_used,
                            normalize_confidence=False,
                        )


def filter_window_predictions(tracks, observed_species):
    # same rule as below but before tracks are split by prediction
    for track in tracks:
        for window_preds in track.window_predictions:
            if window_preds.ebird_ids is None:
                continue
            filtered = []
            for i, ebird_ids in enumerate(window_preds.ebird_ids):
                if ebird_ids is None:
                    continue
                if not species_allowed(observed_species, ebird_ids):
                    filtered.append(i)
            if len(filtered) > 0:
                logging.info(
                    "Region filtering %s",
                    [window_preds.labels[i] for i in filtered],
                )
            window_preds.filter_labels(filtered)


def find_square(squares, lng, lat):
    high = len(squares)
    low = 0
    found = None
    # squares in order of lng so can binary search
    while high >= low:
        mid = (high + low) // 2
        square = squares[mid]
        bounds = square["bounds"]
        if bounds[0] <= lng and bounds[2] >= lng:
            found = mid
            break
        if bounds[2] < lng:
            low = mid + 1
        else:
            high = mid - 1
    if found is None:
        logging.error("Could not find species square for %s, %s", lng, lat)
        return None
    decrement = False
    while True:
        if mid < 0:
            return None
        if mid < len(squares):
            square = squares[mid]
            bounds = square["bounds"]
        if mid > len(squares) or bounds[0] > lng:
            if decrement:
                return None
            decrement = True
            mid = found - 1
            continue

        if bounds[1] <= lat and bounds[3] >= lat:
            return square
            break
        if decrement:
            mid -= 1
        else:
            mid += 1


def merge_neighbours(square, species_meta):
    species_per_month = square["species_per_month"]
    for neighbour in square["neighbours_i"]:
        neighbour_species = species_meta[neighbour]["species_per_month"]
        for species, month_data in neighbour_species.items():
            if species not in species_per_month:
                species_per_month[species] = month_data.copy()
                continue
            for (
                m,
                c,
            ) in month_data.items():
                species_per_month[species][m] += c
    return species_per_month


def species_allowed(observed_species, ebird_ids):
    if isinstance(ebird_ids, str):
        ebird_ids = [ebird_ids]
    if len(ebird_ids) == 0:
        # not a bird species (animal, noise, human, insect...), any location
        return True
    # the geomodel's AllowedSpecies, which leaves out codes it can't score
    allows = getattr(observed_species, "allows", None)
    if allows is not None:
        return allows(ebird_ids)
    # the species lists only have species, subspecies and older codes are
    # matched by their species e.g. comred (2024 a form of) -> redpol1
    return any(
        ebird in observed_species or species_code(ebird) in observed_species
        for ebird in ebird_ids
    )


@functools.lru_cache(maxsize=None)
def ebird_taxonomy():
    from geomodel import EbirdTaxonomy

    return EbirdTaxonomy()


def species_code(ebird_id):
    # the eBird species a code reports as, itself if it is one or is unknown
    return ebird_taxonomy().species_of.get(ebird_id, ebird_id)


def species_by_geomodel(rec_metadata, geo_model):
    location_data = rec_metadata.get("location")
    if location_data is None or location_data.get("lat") is None:
        logging.info("No location data, using ebird species file")
        return species_by_location(rec_metadata)
    from geomodel import recording_week, skipped_area

    lat = location_data["lat"]
    lng = location_data.get("lng")
    area = skipped_area(lat, lng)
    if area is not None:
        logging.info(
            "Not using the geomodel in %s, using ebird species file", area
        )
        return species_by_location(rec_metadata)
    week = recording_week(rec_metadata)
    if week is None:
        logging.info("No recording date, using geomodel species for the whole year")
    allowed = geo_model.allowed_species(lat, lng, week)
    logging.info("Geomodel lat %s lng %s week %s %s", lat, lng, week, allowed)
    return allowed, "geomodel"


def species_by_location(rec_metadata):

    species_file = SRC_DIR / "ebird_species.json"
    if species_file.exists():
        with species_file.open("r") as f:
            species_data = json.load(f)
    else:
        logging.info("No species file")
        return None, None
    location_data = rec_metadata.get("location")
    species_list = set()
    region_code = None
    if location_data is None:
        region_code = "NZ"
        logging.info("No location data assume nz species")
        for species_info in species_data.values():
            region_info = species_info["region"]["info"]
            parent_info = region_info.get("parent")
            if (
                region_info["type"] == "country" and region_info["code"] == region_code
            ) or (parent_info is not None and parent_info["code"] == region_code):
                species_list.update(species_info["species"])
        species_list = list(species_list)
    else:
        species_square_file = SRC_DIR / "ebird_species_per_square.json"
        lat = location_data.get("lat")
        lng = location_data.get("lng")
        if species_square_file.exists():
            with species_square_file.open("r") as f:
                species_square_data = json.load(f)

            square = find_square(species_square_data, lng, lat)
            if square is not None:
                species_per_month = merge_neighbours(square, species_square_data)
                total = 0
                for month in species_per_month.values():
                    total += sum(month.values())
                if total < 30 and len(species_per_month) > 3:
                    logging.info(
                        "Not using atlas square filtering as data is incomplete, falling back to region"
                    )
                else:
                    species_list = list(species_per_month.keys())
                    region_code = square["region_code"]
                    # might decide to filter out rare observations i.e. 1% or lower
                    logging.info("Found species list of %s", species_list)
                    return species_list, region_code

        for code, species_info in species_data.items():
            region_bounds = species_info["region"]["info"]["bounds"]
            if (
                lng >= region_bounds["minX"]
                and lng <= region_bounds["maxX"]
                and lat >= region_bounds["minY"]
                and lat <= region_bounds["maxY"]
            ):
                species_list = species_info["species"]
                region_code = code
                logging.info(
                    "Match lat %s lng %s to region %s ", lat, lng, species_info
                )
                break
    return species_list, region_code


def none_or_str(value):
    if value.lower() in ["none", "null"]:
        return None
    return value


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o",
        "--meta-to-stdout",
        action="count",
        help="Print metadata to stdout instead of saving to file.",
    )
    parser.add_argument(
        "--bird-model",
        # default=["/models/bird-model"],
        type=none_or_str,
        action="append",
        help="Path to bird model",
    )

    parser.add_argument("file", help="Audio file to run on")

    add_geo_model_args(parser)

    parser.add_argument(
        "--analyse-tracks",
        type=str2bool,
        default=False,
        help="Classify human made tracks marked with classify flag, in metadata file",
    )
    add_track_args(parser)

    args = parser.parse_args()
    if args.bird_model is None or len(args.bird_model) == 0:
        # the pre model (noise / human first pass) is no longer run by
        # default, pass it with --bird-model to use it
        args.bird_model = ["/models/bird-model/audioModel.keras"]

    return args


DEFAULT_GEO_MODEL = "/models/geomodel/BirdNET+_Geomodel_V4.0_Global_17K_FP16.tflite"


def add_geo_model_args(parser):
    parser.add_argument(
        "--geo-model",
        default=DEFAULT_GEO_MODEL,
        help="BirdNET+ Geomodel .tflite (its _Labels.txt next to it) that "
        "filters species by location, the default",
    )
    parser.add_argument(
        "--species-json",
        action="store_true",
        help="Filter species by location with the ebird species json files "
        "(ebird_species.json, ebird_species_per_square.json) instead of the "
        "geomodel",
    )
    parser.add_argument(
        "--geo-threshold",
        type=float,
        default=0.1,
        help="Lowest geomodel score for a species to count as expected, "
        "geomodel.SPECIES_THRESHOLDS sets some species lower (morepork)",
    )


def load_geo_model(args):
    if args.species_json:
        logging.info("Filtering by the ebird species files")
        return None
    if not Path(args.geo_model).exists():
        logging.warning(
            "No geomodel at %s, filtering by the ebird species files",
            args.geo_model,
        )
        return None
    from geomodel import GeoModel

    return GeoModel(args.geo_model, threshold=args.geo_threshold)


def add_track_args(parser):
    parser.add_argument(
        "--split-long-tracks",
        type=str2bool,
        default=False,
        help="Split tracks longer than 6 seconds into equal length tracks",
    )
    parser.add_argument(
        "--tracks-by-prediction",
        type=str2bool,
        default=True,
        help="Split and trim tracks by the per window predictions over threshold, "
        "using the max window confidence instead of the mean",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.0,
        help="With --tracks-by-prediction, merge tracks with the same tags at "
        "most this many seconds apart, a negative value turns it off",
    )


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    args = parse_args()
    init_logging()
    t0 = time.time()
    summary = None

    models = []
    for model_file in args.bird_model:
        model = Model(model_file)
        models.append(model)
    geo_model = load_geo_model(args)
    summary = species_identify(
        args.file,
        models,
        args.analyse_tracks,
        geo_model,
        split_long_tracks=args.split_long_tracks,
        tracks_by_prediction=args.tracks_by_prediction,
        merge_gap=args.merge_gap,
    )

    t1 = time.time()

    summary["processing_time_seconds"] = round(t1 - t0, 1)
    if args.meta_to_stdout:
        print(json.dumps(summary, cls=RoundFloats, sort_keys=True, indent=4))
    else:
        audio_file = Path(args.file)
        metadata_file = audio_file.with_suffix(".txt")
        logging.info("Writing metadata to %s", metadata_file)

        if metadata_file.exists():
            with metadata_file.open("r") as f:
                metadata = json.load(f)
        else:
            metadata = {}
        metadata["analysis_result"] = summary
        with metadata_file.open("w") as f:
            json.dump(metadata, f, sort_keys=True, cls=RoundFloats, indent=4)

    return


class RoundFloats(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.floating):
            return float(round(o, 2))
        elif isinstance(o, float):
            return round(o, 2)
        return json.JSONEncoder.default(self, o)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.error("Terminated with error", exc_info=True)
        sys.exit(1)
