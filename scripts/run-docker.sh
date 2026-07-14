docker rm -f trainer

HUB_NAME="trainer1"
IMAGE_NAME="trainer"

docker run --name=$HUB_NAME \
  -d \
  -v \
  -it $IMAGE_NAME \
  /bin/bash