FROM tensorflow/tensorflow:2.19.0

ARG MODEL_VERSION="1.0"


RUN apt-get update && apt-get install ffmpeg -y

RUN apt-get update && \
  apt-get install -qyy \
    -o APT::Install-Recommends=false -o APT::Install-Suggests=false \
    python3 python3-distutils curl ca-certificates libsndfile1
#for opencv
RUN apt-get update
ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Pacific/Auckland
RUN apt-get install -y python3-opencv supervisor
RUN curl -q https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
  python3 get-pip.py --quiet --no-cache-dir

RUN apt-get purge -y curl && apt-get autoremove -y && apt-get clean

COPY requirements.txt .
#using tf image dont need to install it
RUN sed "s/tensorflow~=*/#tensorflow~=/" requirements.txt -i

RUN pip3 install --no-cache-dir -r requirements.txt

WORKDIR /
RUN rm -rf /tmp/workdir

RUN mkdir /models/bird-model -p
RUN wget "https://github.com/TheCacophonyProject/AI-Model/releases/download/audio-v$MODEL_VERSION/audioModel.tar"
RUN tar xzvf audioModel.tar -C /models/bird-model --strip-components=1

# BirdNET+ Geomodel (Apache 2.0) for --geo-model location filtering
ARG GEOMODEL_VERSION="4.0"
ARG GEOMODEL_NAME="BirdNET+_Geomodel_V${GEOMODEL_VERSION}_Global_17K"
RUN mkdir -p /models/geomodel && cd /models/geomodel && \
  wget -q "https://github.com/birdnet-team/geomodel/releases/download/v${GEOMODEL_VERSION}/${GEOMODEL_NAME}_FP16.tflite" && \
  wget -q "https://github.com/birdnet-team/geomodel/releases/download/v${GEOMODEL_VERSION}/${GEOMODEL_NAME}_Labels.txt" && \
  wget -q "https://github.com/birdnet-team/geomodel/releases/download/v${GEOMODEL_VERSION}/SHA256SUMS.txt" && \
  grep -E "_FP16.tflite|_Labels.txt" SHA256SUMS.txt | sha256sum -c - && rm SHA256SUMS.txt

RUN mkdir -p /etc/cacophony
COPY ready.sh .
COPY src /src
RUN mkdir -p /var/log/supervisor
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf


WORKDIR /
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf", "-n"]
