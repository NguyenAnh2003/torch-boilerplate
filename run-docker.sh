docker rm -f trainer

HUB_NAME="trainer"
IMAGE_NAME="template-trainer"
HOME_DIR="${1:-$(pwd)}"
DATA_DIR=""

docker run --name=$HUB_NAME \
  -d \
  -v $HOME_DIR:/home/$HUB_NAME \
  -v /media/vkuai/INT\ 2T/nguyenanh/sentencepiece.bpe.model:/mnt/resources/bpe-model/sentencepiece.bpe.model \
  -it $IMAGE_NAME \
  /bin/bash

# bpe model: -v /media/vkuai/INT 2T/nguyenanh/sentencepiece.bpe.model:/mnt/resources/bpe
# data: -v $DATA_DIR:/mnt/data/ \
