MICRO_BS=128
ARGS="--progbar=True --dim_out=1 --root dataset/ --dset_mode real --sample_steps=100 --precision bfloat16 --micro_batch_size $MICRO_BS --batch_size $MICRO_BS --arch unet-diffscale-big"

echo "lr-ws & sf"
python gen_samples.py $ARGS --dim_in=4 --wheather_priors False --inputs True \
        --pth_in weights/lrws_sf.ckpt --pth_out output/samples/lrws_sf

echo "lr-ws, sf & df"
python gen_samples.py $ARGS --dim_in=13 --wheather_priors True --inputs True \
        --pth_in weights/lrws_sf_df.ckpt --pth_out output/samples/lrws_sf_df

echo "sf & df"
python gen_samples.py $ARGS --dim_in=12 --wheather_priors True --inputs False \
        --pth_in weights/sf_df.ckpt --pth_out output/samples/sf_df
