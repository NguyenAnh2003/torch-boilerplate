docker rm -f trainer

HUB_NAME="trainer"
IMAGE_NAME="template-trainer"
HOME_DIR="/home/vkuai/nguyenanh/torch-boilerplate"
DATA_DIR=""

docker run --name=$HUB_NAME \
  -d \
  -v $HOME_DIR:/home/$HUB_NAME \
  -it $IMAGE_NAME \
  /bin/bash


#  -v $DATA_DIR:/mnt/data/ \
