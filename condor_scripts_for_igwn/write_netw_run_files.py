import sys
sys.path.append('../../')
import os

from ce_stm_funcs import get_ce_stm_networks
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

injection_sampler = 'injection_sampler_v3_z_0.5_10_years'
#injection_sampler = 'injection_sampler_v2'
inj_ver = injection_sampler.split('sampler_')[-1].split('_')[0]

ew_time = 60
cbc_type = 'NSBH'

print(ew_time, cbc_type)

if cbc_type == 'BNS':
    wf_approx = 'IMRPhenomXAS_NRTidalv3'
    if inj_ver == 'v3':
        pop_name = 'pop_m_FP4_spin_NS_fref_5.0_z_MD_lmr_130_BNS_29K_samples_v3_z_0.5_10_years'
    elif inj_ver == 'v2':
        pop_name = 'pop_m_FP4_spin_NS_fref_5.0_z_MD_lmr_130_BNS_109K_samples_v2'
elif cbc_type == 'NSBH':
    wf_approx = 'IMRPhenomNSBH'
    if inj_ver == 'v3':
        pop_name = 'pop_m_FP4_spin_AGU_fref_5.0_z_MD_lmr_130_NSBH_12K_samples_v3_z_0.5_10_years'
    elif inj_ver == 'v2':
        pop_name = 'pop_m_FP4_spin_AGU_fref_5.0_z_MD_lmr_130_NSBH_43K_samples_v2'
    
networks, netw_labels, det_names = get_ce_stm_networks()

sub_template_file = 'submit_job_template.sub'
temp_lines = open(sub_template_file).readlines()

results_dir_base = '../../../data/early_warning/results/'
results_dir = os.path.join(results_dir_base, injection_sampler, cbc_type, f'{ew_time}s')
try:
    res_dir_contents = os.listdir(results_dir)
except FileNotFoundError:
    res_dir_contents = []

all_freqs = [5, 7, 10]
submit_files = []

for netw in networks.keys():
    print('\n', netw)
    if 'LLA' in netw:
        continue
    # Check if the run is already complete
    netw_res_files = [f for f in res_dir_contents if netw in f and '.h5' in f and 'test' not in f]
    if len(netw_res_files) == 0:
        f_low_str = '5, 7, 10'
    else:
        f_low_str = ''
        freqs_complete = [int(float(f.split('_flow_')[-1].split('_')[0])) for f in netw_res_files]
        print('Completed runs found for frequencies:', freqs_complete)
        for freq in all_freqs:
            if freq not in freqs_complete:
                f_low_str += f'{freq}, '
        f_low_str = f_low_str.strip(', ')
        if f_low_str == '':
            print(f'All runs are complete. Skipping...')
            continue

    run_file = f'run_loc_{netw}_{ew_time}s.sh'
    with open(os.path.join(f'./{cbc_type}_{inj_ver}', run_file), 'w') as f:
        f.write('#!/bin/bash\n')
        f.write('echo "====== Contents of working dir ======"\n')
        f.write('ls -lh\n')
        f.write('echo "====== Trying to extract detectors.tar.gz ======"\n')
        f.write('mkdir detectors\n')
        f.write('tar -xvzf detectors.tar.gz -C detectors\n')
        f.write('echo "====== Updated contents of working dir ======"\n')
        f.write('ls -lh\n\n')
        f.write(f'EW_TIME={ew_time}\n\n')

        f.write('/cvmfs/software.igwn.org/conda/envs/igwn-py311/bin/python3 localize_pop_netws.py \\\n')
        f.write(f'\t--network-name {netw} \\\n')
        f.write(f'\t--ifo-files {det_names[netw]["det1"]}:detectors/ifos/{networks[netw]["det1"]}.ifo \\\n')
        f.write(f'\t\t {det_names[netw]["det2"]}:detectors/ifos/{networks[netw]["det2"]}.ifo \\\n')
        f.write(f'\t\t {det_names[netw]["det3"]}:detectors/ifos/{networks[netw]["det3"]}.ifo \\\n')
        f.write(f'\t--input-params-file {pop_name}.h5 \\\n')
        f.write('\t--f-low $1 \\\n')
        f.write(f'\t--waveform-approximant {wf_approx} \\\n')
        f.write('\t--early-warning-time ${EW_TIME} \\\n')
        f.write('\t--ew-lookup-dir ew_time_freq_lookup/ \\\n')
        f.write(f'\t--out-dir ./{cbc_type}_{inj_ver}/${{EW_TIME}}s')

    submit_file = f'submit_{netw}_{ew_time}s.sub'
    with open(os.path.join(f'./{cbc_type}_{inj_ver}', submit_file), 'w') as f:
        for line in temp_lines:
            if 'run_loc_netw_ew_time.sh' in line:
                f.write(line.replace('netw', netw).replace('ew_time', f'{ew_time}s'))
            elif 'POP_NAME =' in line:
                f.write(line.replace('\n', f'{pop_name}\n'))
            elif 'INJ_SAMPLER =' in line:
                f.write(line.replace('\n', f'{injection_sampler}\n'))
            elif ('log' in line or 'output' in line or 'error' in line) and '=' in line:
                f.write(line.replace('netw', 
                                     netw).replace('cbc_type', 
                                                   cbc_type).replace('ew_time', 
                                                                     f'{ew_time}s').replace('inj_ver', inj_ver))
            elif 'f_low_str' in line:
                f.write(line.replace('f_low_str', f_low_str))
            else:
                f.write(line)
    submit_files.append(submit_file)
    
with open(os.path.join(f'./{cbc_type}_{inj_ver}', f'submit_files_{ew_time}s.sh'), 'w') as f:
    for submit_file in submit_files:
        f.write(f'condor_submit {submit_file}\n')