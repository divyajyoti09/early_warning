import h5py
import numpy as np
import os
import sys
sys.path.append('../')
import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
from utils import map_nested_dict
from ce_stm_funcs import get_ce_stm_networks
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import pandas as pd

networks, netw_labels, dets = get_ce_stm_networks()
print(netw_labels)

parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, 
                        allow_abbrev=False)
parser.add_argument("--data-dir", required=True,
                    help="Directory where data resides.")
parser.add_argument("--ew-times", required=True, nargs='+',
                    help="Early warning times for data. Eg. --ew-times 300s 180s 60s")
parser.add_argument("--f-lows", required=True, nargs='+', type=int,
                    help="f-low choices for data. Eg. --f-lows 10 7 5")
parser.add_argument("--cbc-type", required=True,
                    help="BNS / NSBH")
parser.add_argument("--out-dir", default='./',
                    help="Output directory where .csv file will be saved")
parser.add_argument("--out-file", default='test_summary_table.csv',
                    help="Name of the output .csv file")

args = parser.parse_args()

if 'v2' in args.data_dir:
    total_binaries = {'BNS':109267, 'NSBH':43925}
elif 'v3' in args.data_dir:
    total_binaries = {'BNS':29100, 'NSBH':11550}
else:
    raise ValueError("Could not set total binaries. Unidentified population version")

cbc_type = args.cbc_type.upper()

res_dir_parent = args.data_dir

data = {}

for ew_time in args.ew_times:
    data[ew_time] = {}
    for file in os.listdir(os.path.join(res_dir_parent, cbc_type, ew_time)):
        if 'test' in file or '.csv' in file:
            continue
        netw = file.split('_flow_')[0]
        flow = file.split('_flow_')[-1].split('_')[0]
        if flow not in data[ew_time].keys():
            data[ew_time][flow] = {}
        file_path = os.path.join(res_dir_parent, cbc_type, ew_time, file)
        with h5py.File(file_path, 'r') as f:
            data[ew_time][flow][netw] = {key:f[key][:] for key in ['snr', 'sky_area_deg_90']}

print(data.keys())
print(data['60s'].keys())
print(data['60s']['5.0'].keys())
print(data['60s']['5.0']['CE40hA+_CE20hA+_LIA+'].keys())

def cap_sky_area(arr):
    area_idxs = np.where(arr > 41253)[0]
    for idx in area_idxs:
        arr[idx] = 41253
    return(arr)
data_area_capped = map_nested_dict(data, cap_sky_area, skip_keys='snr', verbose=0)

cols_T = list(networks.keys())
df = pd.DataFrame(columns=cols_T)
custom_index_T = []
i = 0
for flow in args.f_lows:
    for ew_time in args.ew_times:
        for netw in cols_T:
            det = (data_area_capped[ew_time][str(float(flow))][netw]['snr'] > 8)
            det_frac = round(sum(det)/total_binaries[cbc_type], 2)
            area_lt_100 = sum((data_area_capped[ew_time][str(float(flow))][netw]['sky_area_deg_90'] < 100) & det)
            
            df.loc[i, netw] = det_frac
            df.loc[i+1, netw] = area_lt_100
        custom_index_T.extend([f'Det. Eff. ({str(flow)}, {ew_time})', f'Area < 100 ({str(flow)}, {ew_time})'])
        i += 2
df.index = custom_index_T
df_inv = df.T
df_inv.index.name = 'Network'
df_inv.to_csv(os.path.join(args.out_dir, args.out_file))