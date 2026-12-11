model_name=PRNet_no_Cycle
root_path_name=./dataset/ETT-small
data_path_name=ETTh2.csv
model_id_name=ETTh2
data_name=ETTh2
seq_len=192
random_seed=2026


# ==========================================
# 1. Ԥ�ⳤ�� 96
# ==========================================
pred_len=96
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --d_model 256 \
      --reduction 4 \
      --itr 1 --batch_size 128 --learning_rate 0.0003 --random_seed $random_seed

# ==========================================
# 2. Ԥ�ⳤ�� 192
# ==========================================
pred_len=192
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --d_model 256 \
      --reduction 2 \
      --itr 1 --batch_size 256 --learning_rate 0.00025 --random_seed $random_seed



# ==========================================
# 3. Ԥ�ⳤ�� 336
# ==========================================
pred_len=336
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --d_model 256 \
      --reduction 2 \
      --itr 1 --batch_size 128 --learning_rate 0.0005 --random_seed $random_seed


# ==========================================
# 4. Ԥ�ⳤ�� 720
# ==========================================
pred_len=720
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --d_model 256 \
      --reduction 4 \
      --itr 1 --batch_size 256 --learning_rate 0.0004 --random_seed $random_seed
