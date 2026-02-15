export CUDA_VISIBLE_DEVICES=0
export CUDA_LAUNCH_BLOCKING=1
export TARGET_PRED_LENGTH=48
python -u run.py \
    --is_training 0 \
    --device cuda \
    --dataset_name solar_magnetogram \
    --train_data_paths /data/zhouyuqing/data_4_23/jsoc_2021_data \
    --valid_data_paths /data/zhouyuqing/11_21/test_data/jsoc_2021_data_split \
    --save_dir checkpoints/8_9_test \
    --gen_frm_dir /data/zhouyuqing/11_21/results_compare_12_16_manual/MotionRNN_main \
    --model_name MotionRNN_PredRNN \
    --reverse_input 1 \
    --img_height 128 \
    --img_width 128 \
    --img_channel 4 \
    --input_length 12 \
    --total_length 24 \
    --num_hidden 64,64,64,64 \
    --filter_size 5 \
    --stride 1 \
    --patch_size 1 \
    --layer_norm 0 \
    --scheduled_sampling 1 \
    --sampling_stop_iter 50000 \
    --sampling_start_value 1.0 \
    --sampling_changing_rate 0.00002 \
    --lr 0.0003 \
    --batch_size 2 \
    --max_iterations 80000 \
    --display_interval 1000 \
    --test_interval 1000 \
    --pretrained_model  /data/zhouyuqing/11_21/MotionRNN/model.ckpt-59950 \
    --num_save_samples 1000
