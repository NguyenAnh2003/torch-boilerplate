docker rm -f trainer

HUB_NAME="trainer"
IMAGE_NAME="template-trainer"
HOME_DIR="${1:-$(pwd)}"
DATA_DIR=""

docker run --name=$HUB_NAME \
  -d \
  -v $HOME_DIR:/home/$HUB_NAME \
  -it $IMAGE_NAME \
  /bin/bash

# bpe model: -v
# data: -v $DATA_DIR:/mnt/data/ \
