docker rm -f trainer

HUB_NAME="trainer1"
IMAGE_NAME="trainer"
HOME_DIR=""
DATA_DIR=""

docker run --name=$HUB_NAME \
  -d \
  -v $HOME_DIR:/home/$HUB_NAME \
  -v $DATA_DIR:/mnt/data/ \
  -it $IMAGE_NAME \
  /bin/bash