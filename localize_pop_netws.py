import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter,ArgumentError
import numpy as np
import localisation_new as loc
from utils import h5pyIO, latlon_deg_to_dms, waveform_gen_base
from ce_stm_funcs import read_ifo_file
from pycbc import detector as pycbc_detector
from pycbc.types.frequencyseries import load_frequencyseries
from copy import deepcopy
from conversions import convert_pesummary_to_pycbc
from pycbc.waveform import fd_waveform_params
import pandas as pd
from tqdm import tqdm
from pycbc.detector import Detector
from scipy.interpolate import interp1d
import logging
from ew_utils import EarlyWarning

parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, 
                        allow_abbrev=False)
parser.add_argument("--network-name", required=True,
                   help="Name to identify network with")
parser.add_argument("--ifo-files", required=True, 
                   nargs='+',
                   metavar='ifo:file_path',
                   help="Provide .ifo file in bilby format for each ifo in the network.")
parser.add_argument("--input-params-file", required=True,
                    help="Path to .h5 file with input parameters in PESummary format")
parser.add_argument("--f-low", required=True, type=float,
                    help="Low frequency cut-off (Hz)")
parser.add_argument("--plot-psds", action="store_true",
                    help="Exports a .png file with PSDs plot")
parser.add_argument("--waveform-approximant", default='IMRPhenomXPHM',
                    help="Waveform approximant to generate signals")
parser.add_argument("--delta-f", type=float, default=1./4,
                    help="Frequency resolution (Hz)")
parser.add_argument("--out-dir", default='./',
                    help="Path to the output directory")
parser.add_argument("--out-file-name",
                    help="Name of the output file. If None, --network-name will be used.")
parser.add_argument("--test", type=int,
                    help="Number of samples to test the code with.")
parser.add_argument("--ew-lookup-dir", default='./',
                    help="Path to the directory containing the early warning lookup tables. " \
                    "If None, current directory will be used to read/write the time-freq table")
# parser.add_argument("--wf-lookup-dir", default='./',
#                     help="Path to the directory containing the pregenerated waveform files. " \
#                     "If None, current directory will be used to read/write the waveform files")

group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--f-high", type=float,
                    help="High frequency cut-off (Hz)")
group.add_argument("--early-warning-time", type=int,
                    help="Early warning time (s) before merger")

args = parser.parse_args()

radius_earth = 6371*1e3 # m

# Create detector objects

ifo_files = {ifo.split(':')[0]: ifo.split(':')[1] for ifo in args.ifo_files}
ifo_files_data = {ifo: read_ifo_file(ifo_files[ifo]) for ifo in ifo_files.keys()}

ifo_data = {}
for ifo in ifo_files_data.keys():
    ifo_data[ifo] = {}

    psd_filepath = os.path.join('/'.join(ifo_files[ifo].split('/')[:-1]), 
                                ifo_files_data[ifo]['power_spectral_density_file'])
    ifo_data[ifo]['psd'] = loc.PSD(psd_filename=psd_filepath)

    lat_deg, lat_min, lat_sec, lat_dir = latlon_deg_to_dms(ifo_files_data[ifo]['latitude'], which='lat')
    lon_deg, lon_min, lon_sec, lon_dir = latlon_deg_to_dms(ifo_files_data[ifo]['longitude'], which='lon')
    
    lattitude = loc.COORDINATE(direction=lat_dir, deg=lat_deg, minutes=lat_min, seconds=lat_sec)
    longitude = loc.COORDINATE(direction=lon_dir, deg=lon_deg, minutes=lon_min, seconds=lon_sec)

    ifo_data[ifo]['detector'] = loc.DETECTOR(label=ifo, 
                                             radius=radius_earth, 
                                             lattitude=lattitude, 
                                             longitude=longitude, 
                                             psd=ifo_data[ifo]['psd'])
    pycbc_detector.add_detector_on_earth(ifo, 
                                         np.deg2rad(ifo_files_data[ifo]['longitude']), 
                                         np.deg2rad(ifo_files_data[ifo]['latitude']), 
                                         yangle=np.deg2rad(ifo_files_data[ifo]['yarm_azimuth']), 
                                         xangle=np.deg2rad(ifo_files_data[ifo]['xarm_azimuth']), 
                                         height=ifo_files_data[ifo]['elevation'], 
                                         xlength=ifo_files_data[ifo]['length']*1000, 
                                         ylength=ifo_files_data[ifo]['length']*1000)

# Plot PSDs if requested
    
if args.plot_psds:
    import pylab as plt
    plt.figure()
    for ifo in ifo_data.keys():
        plt.loglog(ifo_data[ifo]['psd'].f_vals, ifo_data[ifo]['psd'].asd_vals, label=ifo)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('ASD [1/sqrt(Hz)]')
    plt.title('Detector ASDs')
    plt.legend(loc=1)
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'detector_psds.pdf'))

#####################################
# Load data from the parameter file #
#####################################

load_params_file = h5pyIO().load_results_from_h5(args.input_params_file)
params_dict = deepcopy(load_params_file)

config_dict = params_dict.pop("config", None)

# Convert the parameter names in the data files to PyCBC names 

params_dict_PyCBC = convert_pesummary_to_pycbc(params_dict)
logging.info("Checking if any input sample is single value instead of array")
for key, val in params_dict_PyCBC.items():
    if isinstance(val, np.ndarray):
        if len(val) <= 1:
            logging.info(f"{key} is an array of length 1, increasing the length to match the sample length")
            params_dict_PyCBC[key] = np.ones(len(params_dict_PyCBC['mass1']))*val[0]
    else:
        logging.info(f"{key} is not an array. Creating an array of sample length with this value")
        params_dict_PyCBC[key] = np.ones(len(params_dict_PyCBC['mass1']))*val

# Separate the waveform generation parameters and the location parameters

wf_gen_params_dict = {}
location_dict = {}
other_params_dict = {}

for key in params_dict_PyCBC.keys():    
    if key in fd_waveform_params:
        wf_gen_params_dict[key] = params_dict_PyCBC[key]    
    elif key in ['ra', 'dec', 'polarization', 'trigger_time']:
        location_dict[key] = params_dict_PyCBC[key]
    else:
        other_params_dict[key] = params_dict_PyCBC[key]

if 'trigger_time' not in location_dict.keys():
    logging.warning("trigger_time not found in input parameters. Setting trigger_time = numpy.arange(0, len(ra) * 1000, 1000)")
    location_dict["trigger_time"] = np.arange(0, len(location_dict["ra"]) * 1000, 1000)

sample_length = len(params_dict_PyCBC['mass1'])
logging.info(f'\nSample length from file = {sample_length}')

####################################################
# Calculate / load early warning frequency cut-off #
####################################################

if args.f_high:
    f_high_arr = np.array([args.f_high]*sample_length)
elif args.early_warning_time:
    pop_name = args.input_params_file.split('/')[-1].strip('.h5')
    fq_lookup_table_dir = os.path.join(args.ew_lookup_dir, pop_name)
    logging.info('Searching for early warning lookup table in directory: ', fq_lookup_table_dir)

    os.makedirs(fq_lookup_table_dir, exist_ok=True)
    ew_fq_path = os.path.join(fq_lookup_table_dir, f'{args.early_warning_time}_s_freq_table.txt')

    if not os.path.isfile(ew_fq_path):
        logging.warning(f"Lookup table not found! Building the new table")
        m1_arr = wf_gen_params_dict['mass1']
        m2_arr = wf_gen_params_dict['mass2']
        f_high_arr = np.zeros(len(m1_arr))
        for m1, m2, i in tqdm(zip(m1_arr, m2_arr, range(len(m1_arr))), 
                            desc=f'Calculating f_high for early warning time ({args.early_warning_time} s)', 
                            total=sample_length):
            ew_init = EarlyWarning(m1, m2)
            f_high_arr[i] = ew_init.get_frequency_for_ew_time(args.early_warning_time)
        np.savetxt(ew_fq_path, np.c_[m1_arr, m2_arr, f_high_arr], header='mass1 mass2 frequency')
    else:
        logging.info(f"Lookup table found at {ew_fq_path}. Using the existing table")
        m1_arr, m2_arr, f_high_arr = np.loadtxt(ew_fq_path, unpack=True)

#######################################
# Prepare input data for localization #
#######################################

wf_gen_params_dict.update(
    {'approximant': [args.waveform_approximant]*sample_length, 
     'f_lower': [args.f_low]*sample_length, 
     'delta_f': [args.delta_f]*sample_length,
     'f_final': np.array(f_high_arr)+args.delta_f
     }
     )

wf_gen_params_df = pd.DataFrame(wf_gen_params_dict)
wf_gen_params_records = wf_gen_params_df.to_dict(orient='records')
location_df = pd.DataFrame(location_dict)
location_records = location_df.to_dict(orient='records')

if args.test:
    num_samples_out = args.test
else:
    num_samples_out = sample_length

##########################################
# Localize events and calculate sky area #
##########################################

results = {key:np.zeros(num_samples_out) for key in wf_gen_params_dict.keys() if key!='approximant'}
results.update({'approximant':np.array([args.waveform_approximant]*num_samples_out)})
results.update({key:np.zeros(num_samples_out) for key in location_dict.keys()})
results.update({'snr':np.zeros(num_samples_out), 
                'sky_area_deg_90':np.zeros(num_samples_out)})

# pop_name = args.input_params_file.split('/')[-1].strip('.h5')
# wf_files_dir = os.path.join(args.wf_lookup_dir, pop_name)
# logging.info('Searching for pre-generated waveforms in directory: ', wf_files_dir)

# os.makedirs(wf_files_dir, exist_ok=True)

# count_wf = 0
# for i in tqdm(range(num_samples_out), desc='generating waveforms'):
#     hp_files_path = os.path.join(wf_files_dir, f'{i}_hp')
#     hc_files_path = os.path.join(wf_files_dir, f'{i}_hc')
#     if not os.path.isfile(hp_files_path + '.npy'):
#         hpf, hcf, wf_kwargs = waveform_gen_base(wf_gen_params_records[i])
#         np.save(hp_files_path, np.c_[hpf.sample_frequencies.data, np.real(hpf.data), np.imag(hpf.data)])
#         np.save(hc_files_path, np.c_[hcf.sample_frequencies.data, np.real(hcf.data), np.imag(hcf.data)])
#     else:
#         count_wf += 1
# if count_wf > 0:
#     logging.info(f'Found {count_wf} pre-generated waveforms in {wf_files_dir}. Using the existing files.')


for i in tqdm(range(num_samples_out), desc='localizing events'):
    # hp_files_path = os.path.join(wf_files_dir, f'{i}_hp.npy')
    # hc_files_path = os.path.join(wf_files_dir, f'{i}_hc.npy')
    # if os.path.isfile(hp_files_path) and os.path.isfile(hc_files_path):
    #     hpf = load_frequencyseries(hp_files_path)
    #     hcf = load_frequencyseries(hc_files_path)
    # else:
    if f_high_arr[i] <= args.f_low:
        logging.error(f'f_high ({f_high_arr[i]} Hz) >= f_low ({args.f_low} Hz). Skipping this event')
        continue
    
    try:
        hpf, hcf, wf_kwargs = waveform_gen_base(wf_gen_params_records[i])
    except RuntimeError as e:
        logging.error(f'Event {i} failed to generate with {args.waveform_approximant}. Event parameters: {wf_gen_params_records[i]}')
        logging.error(e)
        logging.error('Trying with IMRPhenomXPHM')
        wf_gen_params_records[i]['approximant'] = 'IMRPhenomXPHM'
        wf_gen_params_records[i].pop('lambda2')
        try:
            hpf, hcf, wf_kwargs = waveform_gen_base(wf_gen_params_records[i])
        except RuntimeError as e:
            logging.error(f'Event {i} failed to generate with IMRPhenomXPHM. Event parameters: {wf_gen_params_records[i]}')
            logging.error(e)
            logging.error('Skipping event')
            continue
    F_p = {}
    F_c = {}
    signal_int = {}
    frequency_vector = np.arange(args.f_low, f_high_arr[i]+args.delta_f, args.delta_f)

    for ifo_key in ifo_data:
        detector = ifo_data[ifo_key]['detector']
        ra = location_records[i]['ra']
        dec = location_records[i]['dec']
        psi = location_records[i]['polarization']
        gps = location_records[i]['trigger_time']
        Fp, Fc = Detector(detector.label).antenna_pattern(ra, 
                                                          dec, 
                                                          psi, 
                                                          gps)
        F_p[detector.label] = Fp
        F_c[detector.label] = Fc
        try:
            hpvec = np.array([Fp*hpf.at_frequency(f) for f in frequency_vector])
            hcvec = np.array([Fc*hcf.at_frequency(f) for f in frequency_vector])
        except Exception as e:
            logging.error(e)
            logging.error(wf_gen_params_records[i])
            logging.error(f_high_arr[i])
        signal_int[detector.label] = interp1d(frequency_vector, 
                                              abs(hpvec + hcvec)**2)
    r_vec = loc.pol_to_cart(radius = 1, 
                            theta_deg = dec*180/np.pi, 
                            phi_deg = ra*180/np.pi)
    P = loc.projection_matrix(r_vec/np.sqrt(np.sum(r_vec**2)))

    snr_vec, sigma_f_vec, sigma_t_vec, M = loc.fisher_matrix(args.f_low, 
                                                             f_high_arr[i], 1, 
                                                             signal_int, 
                                                             [ifo['detector'] for ifo in ifo_data.values()])

    M_projected = loc.fisher_matrix_projected(M, P)
    snr = (np.sum(snr_vec**2))**0.5
    try:
        sky_area_deg_90 = loc.skyarea(M_projected, conf_int=0.9)
    except Exception as e:
        logging.error(f'Event {i} failed. Event parameters: {wf_gen_params_records[i]}, {location_records[i]}')
        logging.error(e)
        continue
    if sky_area_deg_90 > 41253:
        sky_area_deg_90 = 41253
    for key in wf_gen_params_dict.keys():
        if key == 'approximant':
            continue
        try:
            results[key][i] = wf_gen_params_records[i][key]
        except KeyError as e:
            logging.error(f'Key {key} not found in wf_gen_params_records for event {i}. Setting {key} to 0')
            results[key][i] = 0
    for key in location_dict.keys():
        results[key][i] = location_records[i][key]
    results['snr'][i] = snr
    results['sky_area_deg_90'][i] = sky_area_deg_90

if args.out_file_name:
    if args.test:
        out_file_name = 'test_' + args.out_file_name
    else:
        out_file_name = args.out_file_name
else:
    out_file_name = '_'.join([args.network_name, 'flow', str(args.f_low)])
    if args.f_high:
        out_file_name = '_'.join([out_file_name, 'fhigh', str(args.f_high), 'sky_area_loc90.h5'])
    elif args.early_warning_time:
        out_file_name = '_'.join([out_file_name, 'ew_time', str(args.early_warning_time), 'sky_area_loc90.h5'])
    if args.test:
        out_file_name = 'test_' + out_file_name

if not os.path.isdir(args.out_dir):
    os.makedirs(args.out_dir, exist_ok=True)
out_file_path = os.path.join(args.out_dir, out_file_name)

logging.info(f'\nSaving results to {out_file_path}')
h5pyIO().save_results_to_h5(pd.DataFrame(results), out_file_path)
logging.info('Done!')

if args.test:
    import h5py
    logging.info(f'\nTest run completed. Results saved to {out_file_path}')
    logging.info(f'Number of samples processed: {num_samples_out}')
    logging.info(f'Number of samples in input file: {sample_length}')
    logging.info('Data in output file:')
    with h5py.File(out_file_path, 'r') as f:
        for key in ['snr', 'sky_area_deg_90']:
            logging.info(f"{key}: {f[key][:]}")
