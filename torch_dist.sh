#!/bin/bash





###########different momentum close to 1

#CUDA_VISIBLE_DEVICES=0 python -u train_val.py --lr 0.1 --theta 0.99 --zeta 0.7 --decay_time 9375 --Algorithm "QHM" --epoch 100 > log_seed/0.txt 2>&1 &

#CUDA_VISIBLE_DEVICES=1 python -u train_val.py --lr 0.1 --theta 0.99 --zeta 1.0 --decay_time 9375 --Algorithm "QHM" --epoch 100 > log_seed/1.txt 2>&1 &

#CUDA_VISIBLE_DEVICES=2 python -u train_val.py --lr 0.001 --theta 0.99  --decay_time 9375 --Algorithm "SHB" --epoch 100 > log_seed/2.txt 2>&1 &

#CUDA_VISIBLE_DEVICES=3 python -u train_val.py --lr 0.1 --theta 0.99 --zeta 0.99 --decay_time 9375 --Algorithm "QHM" --epoch 100 > log_seed/3.txt 2>&1 &
 

 


 
# ###########5.2.1 Adam


# CUDA_VISIBLE_DEVICES=0 python -u train_val.py --lr 0.003  --Algorithm "QHMAdam" --epoch 200 > log_seed/0.txt 2>&1 &
 
# CUDA_VISIBLE_DEVICES=1 python -u train_val.py --lr 0.003   --theta 0.9  --zeta 0.99  --Algorithm "LION"  --epoch 200  > log_seed/1.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=2 python -u train_val.py --lr 0.003  --theta 0.9  --zeta 0.999  --Algorithm "ADAMW" --epoch 200   > log_seed/2.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=3 python -u train_val.py --lr 0.003  --Algorithm "Ada2m" --epoch 200 > log_seed/3.txt 2>&1 &

# ###########momentum changes

CUDA_VISIBLE_DEVICES=0 python -u train_val.py --lr 0.01  --theta 0.88  --Algorithm "SGDM"  --epoch 200 > log_seed/0.txt 2>&1 &
 
CUDA_VISIBLE_DEVICES=1 python -u train_val.py --lr 0.01  --theta 0.9  --Algorithm "SGDM"  --epoch 200  > log_seed/1.txt 2>&1 &

CUDA_VISIBLE_DEVICES=2 python -u train_val.py --lr 0.01  --theta 0.92    --Algorithm "SGDM"  --epoch 200   > log_seed/2.txt 2>&1 &

CUDA_VISIBLE_DEVICES=3 python -u train_val.py --lr 0.01  --theta 0.94    --Algorithm "SGDM"  --epoch 200 > log_seed/3.txt 2>&1 &

 

###########5.2.2 ASHB


# CUDA_VISIBLE_DEVICES=0 python -u train_val.py --lr 0.05  --Algorithm "ASHB" --epoch 200 > log_seed/0.txt 2>&1 &
 
# CUDA_VISIBLE_DEVICES=1 python -u train_val.py --lr 0.01 --Algorithm "ASHB"  --epoch 200  > log_seed/1.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=2 python -u train_val.py --lr 0.05  --theta 0.9    --Algorithm "SGDM"  --epoch 200   > log_seed/2.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=3 python -u train_val.py --lr 0.05 --theta 0.9    --zeta 0.7  --Algorithm "QHM" --epoch 200 > log_seed/3.txt 2>&1 &

# ###########5.2.3 Adam vision trans


# CUDA_VISIBLE_DEVICES=0 python -u train_val.py --lr 0.0005   --Algorithm "QHMAdam" --epoch 100 > log_seed/0.txt 2>&1 &
 
# CUDA_VISIBLE_DEVICES=1 python -u train_val.py --lr 0.0005   --theta 0.9  --zeta 0.99  --Algorithm "LION"  --epoch 100  > log_seed/1.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=2 python -u train_val.py --lr 0.0005   --theta 0.9  --zeta 0.999  --Algorithm "ADAMW" --epoch 100   > log_seed/2.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=3 python -u train_val.py --lr 0.0005   --Algorithm "Ada2m" --epoch 100 > log_seed/3.txt 2>&1 &



# ###########tular learning

# cd "$SLURM_SUBMIT_DIR"

# CUDA_VISIBLE_DEVICES=0 python -u train_val-tabular.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-tabular/covertype \
#   --Algorithm "QHMAdam" --lr 0.001 --epoch 40 \
#   > log_seed/0.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=1 python -u train_val-tabular.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-tabular/covertype \
#   --Algorithm "LION" --lr 0.0001 --theta 0.9 --zeta 0.99 --epoch 40 \
#   > log_seed/1.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=2 python -u train_val-tabular.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-tabular/covertype \
#   --Algorithm "ADAMW" --lr 0.001 --theta 0.9 --zeta 0.999 --epoch 40 \
#   > log_seed/2.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=3 python -u train_val-tabular.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-tabular/covertype \
#   --Algorithm "Ada2m" --lr 0.001 --epoch 40 \
#   > log_seed/3.txt 2>&1 &


# ###########time serious

# CUDA_VISIBLE_DEVICES=0 python -u train_val-timeser.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-time/UCRArchive_2018 \
#   --ucr_name ElectricDevices \
#   --Algorithm "QHMAdam" --lr 0.001 --epoch 30 \
#   > log_seed/0.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=1 python -u train_val-timeser.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-time/UCRArchive_2018 \
#   --ucr_name ElectricDevices \
#   --Algorithm "LION" --lr 0.001 --theta 0.9 --zeta 0.99 --epoch 30 \
#   > log_seed/1.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=2 python -u train_val-timeser.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-time/UCRArchive_2018 \
#   --ucr_name ElectricDevices \
#   --Algorithm "ADAMW" --lr 0.001 --theta 0.9 --zeta 0.999 --epoch 30 \
#   > log_seed/2.txt 2>&1 &

# CUDA_VISIBLE_DEVICES=3 python -u train_val-timeser.py \
#   --data_root /gf3/home/suntao/QHM-adaHB/CIFAR/dataset-time/UCRArchive_2018 \
#   --ucr_name ElectricDevices \
#   --Algorithm "Ada2m" --lr 0.001 --epoch  30 \
#   > log_seed/3.txt 2>&1 &











wait

echo 'finish!'

# python -u ResNet18_Cifar100.py > output/ResNet-cifar100-seed.txt 2>&1