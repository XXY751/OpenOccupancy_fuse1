#!/bin/bash

cd $(readlink -f `dirname $0`)
# conda activate occ
export PYTHONPATH="."
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
echo $1
if [ -f $1 ]; then
  config=$1
else
  echo "need a config file"
  exit
fi

bash tools/dist_train.sh $config $2 ${@:3}

