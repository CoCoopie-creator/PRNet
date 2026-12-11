#!/bin/bash

# iTransformer architecture settings follow the official multivariate scripts.
model_name=iTransformer
root_path_name=./dataset/weather
data_path_name=weather.csv
model_id_name=Weather
data_name=custom
seq_len=336
random_seed=2023

for pred_len in 96 192 336 720
do
case $pred_len in
  96) d_model=512; d_ff=512 ;;
  192) d_model=512; d_ff=512 ;;
  336) d_model=512; d_ff=512 ;;
  720) d_model=512; d_ff=512 ;;
esac

python -u run.py \
  --random_seed $random_seed \
  --is_training 1 \
  --root_path $root_path_name \
  --data_path $data_path_name \
  --model_id ${model_id_name}_${seq_len}_${pred_len} \
  --model $model_name \
  --data $data_name \
  --features M \
  --seq_len $seq_len \
  --label_len 48 \
  --pred_len $pred_len \
  --e_layers 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --n_heads 8 \
  --d_model $d_model \
  --d_ff $d_ff \
  --dropout 0.1 \
  --activation gelu \
  --factor 1 \
  --class_strategy projection \
  --use_norm 1 \
  --des Exp \
  --train_epochs 30 \
  --patience 5 \
  --lradj type1 \
  --itr 1 \
  --batch_size 32 \
  --learning_rate 0.0001
done
