#python write_data_to_csv.py \
#    --data-dir /home/divyajyoti/ACADEMIC/Projects/CE_STM/MMA/data/early_warning/results/injection_sampler_v3_z_0.5_10_years \
#    --ew-times 300s 180s 60s \
#    --f-lows 10 7 5 \
#    --cbc-type bns \
#    --out-dir ./ \
#    --out-file test.csv

python write_data_to_csv.py \
    --data-dir /home/divyajyoti.nln/CE_STM/MMA/data/early_warning/results/injection_sampler_v2 \
    --ew-times 300s 180s 60s \
    --f-lows 10 7 5 \
    --cbc-type bns \
    --out-dir /home/divyajyoti.nln/CE_STM/MMA/plots \
    --out-file summary_table_bns_frac_inj_sampler_v2.csv
