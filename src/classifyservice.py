import threading
import socket
import logging
import os
import argparse
import json
import traceback

from logs import init_logging


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--service_socket",
        default="/etc/cacophony/audio-classifier",
        help="Socket name",
    )

    parser.add_argument(
        "--bird-model",
        type=str,
        action="append",
        help="Path to bird model",
    )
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
        help="Split and trim tracks by the per window predictions over threshold",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.0,
        help="With --tracks-by-prediction, merge tracks with the same tags at "
        "most this many seconds apart, a negative value turns it off",
    )

    from analyse import add_geo_model_args

    add_geo_model_args(parser)

    args = parser.parse_args()
    if args.bird_model is None or len(args.bird_model) == 0:
        # the pre model (noise / human first pass) is no longer run by
        # default, pass it with --bird-model to use it
        args.bird_model = ["/models/bird-model/audioModel.keras"]

    return args


# Links to socket and continuously waits for 1 connection
def main():
    init_logging()
    args = parse_args()

    service = ClassifyService(
        args.service_socket,
        args.bird_model,
        args,
        split_long_tracks=args.split_long_tracks,
        tracks_by_prediction=args.tracks_by_prediction,
        merge_gap=args.merge_gap,
    )
    try:
        service.run()
    except KeyboardInterrupt:
        logging.info("Keyboard interupt closing down")
    except PermissionError:
        logging.error("Error with permissions", exc_info=True)
    except:
        logging.error("Error with service restarting", exc_info=True)


class ClassifyService:
    def __init__(
        self,
        socket_path,
        model_files,
        args,
        split_long_tracks=False,
        tracks_by_prediction=True,
        merge_gap=1.0,
    ):
        from model import Model
        from analyse import load_geo_model

        self.split_long_tracks = split_long_tracks
        self.tracks_by_prediction = tracks_by_prediction
        self.merge_gap = merge_gap
        self.socket_path = socket_path
        self.models = []
        for model_file in model_files:
            model = Model(model_file)
            self.models.append(model)
        self.geo_model = load_geo_model(args)

    def run(self):
        logging.info("Running on %s", self.socket_path)
        try:
            os.unlink(self.socket_path)
        except OSError:
            if os.path.exists(self.socket_path):
                raise

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.socket_path)
        sock.listen(1)

        while True:
            logging.info("waiting for jobs")
            connection, client_address = sock.accept()
            t = threading.Thread(
                target=classify_job,
                args=(
                    self.models,
                    self.geo_model,
                    connection,
                    client_address,
                    self.split_long_tracks,
                    self.tracks_by_prediction,
                    self.merge_gap,
                ),
            )
            t.start()


def classify_job(
    models,
    geo_model,
    clientsocket,
    addr,
    split_long_tracks=False,
    tracks_by_prediction=True,
    merge_gap=1.0,
):
    from analyse import species_identify, RoundFloats

    try:
        job = read_all(clientsocket).decode()
        logging.info("Received job %s", job)
        if len(job) == 0:
            logging.error("Client disconnected")
            return
        args = json.loads(job)
        try:
            job = ClassifyJob.from_dict(**args)
        except Exception as e:
            logging.error("Could not parse job", exc_info=True)
            clientsocket.sendall(
                json.dumps({"error": f"Could not parse job {e}"}).encode()
            )
            return
        logging.info("Classifying %s", job)
        metadata = {}
        metadata["analysis_result"] = species_identify(
            job.file,
            models,
            job.analyse_tracks,
            geo_model,
            split_long_tracks=split_long_tracks,
            tracks_by_prediction=tracks_by_prediction,
            merge_gap=merge_gap,
        )

        response = clientsocket.sendall(json.dumps(metadata, cls=RoundFloats).encode())
        if response:
            logging.error("Error sending data to socket %s", response)
    except BrokenPipeError:
        logging.error(
            "Error sending metadata for job %s too %s",
            job.file,
            addr,
            exc_info=True,
        )
    except Exception as e:
        logging.error("Error classifying job %s", job.file, exc_info=True)
        clientsocket.sendall(
            json.dumps(
                {"error": f"Error classifying {traceback.format_exc()}"}
            ).encode()
        )
        raise e
    finally:
        try:
            clientsocket.close()
        except:
            pass


def read_all(socket):
    size = 4096
    data = bytearray()

    while size > 0:
        packet = socket.recv(size)
        data.extend(packet)
        if len(packet) < size:
            break
    return data


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


import attr


@attr.s
class ClassifyJob:
    file = attr.ib()
    analyse_tracks = attr.ib()

    def as_dict(self):
        return attr.asdict(self)

    @classmethod
    def from_dict(cls, file, analyse_tracks):
        return cls(file=file, analyse_tracks=analyse_tracks)


if __name__ == "__main__":
    main()
