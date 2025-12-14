#!/usr/bin/env bash

gpus=0

data_name=LEVIR
net_G=base_transformer_pos_s4_dd8
split=test
project_name=0.25LEVIR
#CML 0.67
#CML+CCL 0.68
#
#yong
#EDLonly
#LEVIR-DG-MIOU-BASELINE-S
#CML+CCL+DCL
checkpoint_name=best_ckpt.pt

python eval_cd.py --split ${split} --net_G ${net_G} --checkpoint_name ${checkpoint_name} --gpu_ids ${gpus} --project_name ${project_name} --data_name ${data_name}

