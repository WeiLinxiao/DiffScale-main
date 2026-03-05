MICRO_BS=16
NUM_STEPS=300000
LOG_INTV=10000
SAVE_INTV=75000
ARGS="--progbar=True --dim_out=1 --root dataset/ --dset_mode real --precision bfloat16 --num_training_steps $NUM_STEPS --log_interval $LOG_INTV --save_interval $SAVE_INTV --micro_batch_size $MICRO_BS --batch_size 128 --lr 0.0001 --arch unet-diffscale-big"

echo "lr-ws & sf"
python train.py $ARGS --dim_in=4 --wheather_priors False --inputs True --pth_out outputs/lrws_sf/model.ckpt

echo "lr-ws, sf & df"
python train.py $ARGS --dim_in=13 --wheather_priors True --inputs True --pth_out outputs/lrws_sf_df/model.ckpt

echo "sf & df"
python train.py $ARGS --dim_in=12 --wheather_priors True --inputs False --pth_out outputs/sf_df/model.ckpt
