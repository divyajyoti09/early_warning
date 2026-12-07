#!/usr/bin/env python3

import os
import glob
import argparse
from itertools import groupby
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from astropy import units as u
from astropy.coordinates import Distance

from net_adapter import load_mapped_networks

snr_th = 10.0
ce_tech = ['hAp', 'hAL', 'lAp', 'lAL']  # Technology choices for CE detectors
fmins = [7]
# [7, 10, 15]

# Define broad themes and metrics to be presented
themes = [
    ('\n', [('det_rate', 'GW Detection\nEfficiency')
    ]),
    ('GW < 100 $\mathrm{deg}^2$\nShallow EM Observation', [
        ('sa_100', 'GW Localized'),
        ('gamma_100', 'GW+$\gamma$-ray'),
        ('xray_100', r'GW+X-ray'),
        ('ir_100', r'GW+IR'),
        ('opt_100', r'GW+Optical'),
        ('radio_100', 'GW+Radio'),
    ]),
    ('GW < 10 $\mathrm{deg}^2$\nMedium EM Observation', [
        ('sa_10', 'GW Localized'),
        ('gamma_10', 'GW+$\gamma$-ray'),
        ('xray_10', r'GW+X-ray'),
        ('ir_10', r'GW+IR'),
        ('opt_10', r'GW+Optical'),
        ('radio_10', 'GW+Radio'),
    ]),
    ('GW < 1 $\mathrm{deg}^2$\nDeep EM Observation', [
        ('sa_1', 'GW Localized'),
        ('gamma_1', 'GW+$\gamma$-ray'),
        ('xray_1', r'GW+X-ray'),
        ('ir_1', r'GW+IR'),
        ('opt_1', r'GW+Optical'),
        ('radio_1', 'GW+Radio'),
    ]),
]

#colormaps for each EM instrument
# cmap_by_family = {
#     'det_rate': plt.get_cmap('Greens').resampled(256),
#     'sa':       plt.get_cmap('Greens').resampled(256),
#     'gamma':    plt.get_cmap('Oranges').resampled(256),
#     'x':        plt.get_cmap('Purples').resampled(256),
#     'IR':       plt.get_cmap('Reds').resampled(256),
#     'opt':      plt.get_cmap('Blues').resampled(256),
#     'radio':    mcolors.LinearSegmentedColormap.from_list("custom_Pinks", [
#         "#fbe6fa", "#fbdff9", "#f6b6f1", "#ef8be8",
#         "#eb70e2", "#e85bde", "#e13bd5", "#d71cc9"
#     ], N=256)
# }

cmap_by_family = {
    'det_rate': mcolors.LinearSegmentedColormap.from_list("custom_Okabe_green", ['#E6FFF8', '#8AFFE0', '#5CFFD3', '#00FFBB', '#00D199',\
                                                                                 '#009E73', '#007556', '#004734', '#001A13'], N=256),
    'sa':       mcolors.LinearSegmentedColormap.from_list("custom_Okabe_green", ['#E6FFF8', '#8AFFE0', '#5CFFD3', '#00FFBB', '#00D199',\
                                                                                 '#009E73', '#007556', '#004734', '#001A13'], N=256),
    'gamma':    mcolors.LinearSegmentedColormap.from_list("custom_Okabe_orange", ['#FFF7E6', '#FFE8B8', '#FFDA8A', '#FFCB5C', '#FFBD2E',\
                                                                                 '#FFAE00', '#E69F00', '#A37000', '#755000'], N=256),
    'xray':     mcolors.LinearSegmentedColormap.from_list("custom_Okabe_purple", ['#F8EDF3', '#EBCBDD', '#DFAAC7', '#CC79A7', '#C5679B', '#B94685',\
                                                                                 '#983A6D', '#762D55', '#55203D', '#341425'], N=256),
    'ir':       mcolors.LinearSegmentedColormap.from_list("custom_Okabe_red", ['#FFECE6', '#FFCBB8', '#FFA98A', '#FF875C', '#FF662E', '#FF4400', '#D53900',\
                                                                                 '#A32C00', '#751F00', '#471300'], N=256),
    'opt':      mcolors.LinearSegmentedColormap.from_list("custom_Okabe_blue", ['#E6F6FF', '#B8E5FF', '#5CC3FF', '#2EB2FF', '#00A2FF', '#0084D1', '#0072B2',\
                                                                                 '#004A75', '#002D47', '#00101A'], N=256),
    'radio':    mcolors.LinearSegmentedColormap.from_list("custom_Okabe_yellows", ['#FDFCE7', '#FAF6BD', '#F6F092', '#F3EA68', '#F0E442',\
                                                                                 '#ECDD13', '#C1B610', '#978E0C'], N=256)
}


#instruments included
radio_dets = ['VLA', 'ngVLA', 'ngVLA Tiling', 'SKA', 'DSA2000']
gamma_dets = ['Fermi', 'BAT']
optical_dets = ['Rubin']

#sensitivities
#gamma for typical short grb
radio_rms = [4.2, 0.24, 1.0, 1.3, 0.6]                   #ujy
# gamma_flux = [8e-8]                          #erg/cm2/s

h_keV_s = 4.136e-18       # Planck's constant in keV*s
Mpc_to_cm = 3.086e24      # 1 Mpc in cm
keV_to_erg = 1.602e-9     # 1 keV = 1.602e-9 erg
pc_cm = 3.0857e18

def radio_lum_density(obj_type):
    '''
    Have different values depending on type of source (intrinsic modeling)
    '''
    if obj_type.lower() == 'bbh':
        L_dense = 3e29
    elif obj_type.lower()=='bns':
        L_dense = 2e26
    
    return L_dense


def opt_lum_density(obj_type):
    '''
    Have different values depending on type of source (intrinsic modeling)
    '''
    if obj_type.lower() == 'bbh':
        L_dense = 3e27
    elif obj_type.lower()=='bns':
        L_dense = 1
    
    return L_dense

def ir_lum_density(obj_type):
    if obj_type.lower() == 'bbh':
        L_dense = 4e28
    elif obj_type.lower()=='bns':
        L_dense = 1
    
    return L_dense

def xray_lum_density(obj_type):
    if obj_type.lower() == 'bbh':
        L_dense = 2e26
    elif obj_type.lower()=='bns':
        L_dense = 1
    
    return L_dense


def prompt_e_iso(obj_type):
    '''
    Have different values depending on type of source (intrinsic modeling)
    '''
    if obj_type.lower() == 'bbh':
        e_iso = 1e51
    elif obj_type.lower()=='bns':
        e_iso = 1e51
    
    return e_iso

def radio_dist(rms_ujy, obj_type):
    '''
    Calculate lines for detector distance
    input: 
        RMS in ujy/beam 
    return: 
        distance in mpc
    '''
    limit = ((5 * rms_ujy) * 1e-6 * 1e-23)     #ergs/s/hz/cm2
    #assuming 1 hz freq range and 1 second

    rad_dist_cm = np.sqrt(radio_lum_density(obj_type) / (limit * 4 * np.pi))
    rad_dist_pc = rad_dist_cm / pc_cm
    dist_mpc = rad_dist_pc / 1e6
    
    return dist_mpc / 1000


def optical_dist(obj_type):
    '''
    Calculate lines for detector distance
    '''
    L_nu = opt_lum_density(obj_type) * u.erg / u.s / u.Hz   # your specific luminosity
    d = 10 * u.pc

    f_nu = (L_nu / (4 * np.pi * d**2)).to(u.Jy)
    M_AB = f_nu.to(u.ABmag)
    
    m_lim = 24.0
    distmod = m_lim - M_AB.value
    dist_gpc = Distance(distmod=distmod).to(u.Gpc)
    
    return dist_gpc.value


def ir_dist(obj_type, loc):
    '''
    Calculate lines for detector distance
    '''
    L_nu = ir_lum_density(obj_type) * u.erg / u.s / u.Hz   # your specific luminosity
    d = 10 * u.pc
    
    f_nu = (L_nu / (4 * np.pi * d**2)).to(u.Jy)
    M_AB = f_nu.to(u.ABmag)
    
    if loc ==1: 
        m_lim = 25.64
    elif loc ==10: 
        m_lim = 23.14
        
    distmod = m_lim - M_AB.value
    dist_gpc = Distance(distmod=distmod).to(u.Gpc)
    
    return dist_gpc.value


def xray_dist(obj_type, loc): 
    
    if loc == 1: 
        l_dense_lim = 2.4e-13     #erg/cm2/s
    elif loc ==10: 
        l_dense_lim = 0.26e-10
    elif loc ==100: 
        l_dense_lim = 0.26e-10
        
    source_val = xray_lum_density(obj_type) * 2.4e18     # to ergs/s, getting rid of hz (EP 0.3-10keV)
    
    xray_dist_cm = np.sqrt(source_val / (l_dense_lim * 4 * np.pi))*u.cm
    xray_dist_gpc = xray_dist_cm.to(u.Gpc)
    print(xray_dist_gpc)
    
    return xray_dist_gpc.value
    

def gamma_dist(obj_type, detector, T90): 
    '''
    Calculate horizon distance for gamma ray detectors
    Inputs: 
        obj_type : bbh or bns
        detector : Fermi, BAT
        T90 : burst duration in s
    outputs: 
        horizon distance 
    '''
    E_iso = prompt_e_iso(obj_type)          # erg, isotropic-equivalent prompt energy
    
    if detector.lower() == 'fermi':     
        phot_min = 0.5                           #photons/cm2/s, https://fermi.gsfc.nasa.gov/science/instruments/gbm.html
        E_avg_keV = 100
        F_min = phot_min * E_avg_keV * keV_to_erg
    if detector.lower() == 'bat': 
        F_min = 1e-8                             # erg/cm^2/s, BAT flux sensitivity limit, https://swift.gsfc.nasa.gov/

    # Convert flux limit to fluence
    fluence_min = F_min * T90     # erg/cm^2

    # Horizon distance from 4pid^2
    D_cm = np.sqrt(E_iso / (4 * np.pi * fluence_min))

    # Convert to gpc
    D_Mpc = D_cm / Mpc_to_cm
    D_Gpc = D_Mpc / 1000
    
    return D_Gpc

def columns():
    """
    The full list of columns to be plotted with entries: net_name, column_label, family, fmin_label

    net_name must match the prefix of the network HDF5 filename.
    For example, net1_ce10__CE40hAp_10_CE20hAp_10_LIAp_10.hdf5.
    """

    # Make the 'l' for low circulating power of 1 MW distinguishable from capital I.
    ell = lambda c: c.replace('l', r'$\ell$')

    single = [
        ('net7', 'CE40hAp+CE20hAp+ET-D', 'CE40+CE20+ET'),
        ('net8a', 'CE40hAp+ET-D', 'CE40+ET      '),
        ('net8b', 'CE40hAp+ET-2L', 'CE40+ET      '),
    ]
    
    out = []
    # For the first network family: CE40 + CE20 + Ip, create columns for each CE fmin.
    for f in fmins:
        for nm, c in zip(['net5a', 'net5b', 'net6a', 'net6b'], ce_tech):
            out.append((f'{nm}_ce{f}', f'CE40{ell(c)}+ET-D+LIA+',
                        'CE40+ET+LI  ', f'{f} Hz'))
        
        for i, c in enumerate(ce_tech):
            out.append((f'net{i + 1}_ce{f}', f'CE40{ell(c)}+CE20{ell(c)}+LIA+',
                        'CE40+CE20+LI', f'{f} Hz'))
        
            
        for prefix, label, family in single:
            out.append((f'{prefix}_ce{f}', label, family, f'{f} Hz'))

    return out


def x_positions(cols, gap_fmin=0.5, gap_fam=0.05):
    """ Creating spaces between columns when family or sub-group changes for better distinction."""

    xs = []
    x = 0.0

    for j, (_, _, family, fmin) in enumerate(cols):
        if j:
            prev_family, prev_fmin = cols[j - 1][2], cols[j - 1][3]

            # if family != prev_family:
            #     x += 1 + gap_fam     # new family -> small gap
            if fmin != prev_fmin:
                x += 1 + gap_fmin    # same family, new fmin -> small gap
            elif family != prev_family:
                x += 1 + gap_fam     # new family -> small gap
            else:
                x += 1               # same subgroup

        xs.append(x)
    return xs

def spans(cols, field):
    """
    Group consecutive columns that share the same family or fmin label.
    Eg. ('CE40 + CE20 + Ip', 0, 12)  # This family spans columns 0 to 11.
    """

    out, i = [], 0
    for value, grp in groupby(range(len(cols)), key=lambda j: cols[j][field]):
        n = len(list(grp))
        out.append((value, i, i + n))
        i += n

    return out


def text_color(rgba):
    # Pick black or white text depending on the brightness of cells using luminance weights.
    r, g, b, _ = rgba
    return 'black' if (0.299 * r + 0.587 * g + 0.114 * b) > 0.55 else 'white'


def load_networks(networks_dir):
    # One HDF5 file per network. The key is the filename prefix before '__'.
    nets = {}

    for fp in sorted(glob.glob(os.path.join(networks_dir, '*.hdf5'))):
        short = os.path.splitext(os.path.basename(fp))[0].split('__')[0]
        # Loading errors
        with h5py.File(fp, 'r') as f:
            nets[short] = dict(
                snr=f['snr'][:],
                is_det=f['is_detected'][:],
                sky=f['sky_area_90'][:],
                sig_dL=f['errors/sigma_dL'][:],
                sig_chi1=f['errors/sigma_chi1z'][:],
                dL=f['event_parameters/dL'][:],
                z=f['event_parameters/z'][:],
                n_total=int(f.attrs['total_events']),
                n_det=int(f.attrs['detected_events']),
            )

    return nets


def metrics_for(d, obj_type):
    """Turn one network's raw arrays into the metrics we display. (Apply appropriate guards)"""
    snr, det, sky, z = d['snr'], d['is_det'], d['sky'], d['z']

    # Population reach: detection rate, reach and loudness
    m = {
        'det_rate': 100.0 * d['n_det'] / d['n_total'],
        'hi_z': int((det & (z > 5)).sum()),
        'loud': int((snr > 100).sum())
    }
    
    m['num_det'] = d['n_det']
    
    # BH spin:
    chi1 = d['sig_chi1']
    ok = det & np.isfinite(chi1) & (chi1 > 0)
    m['chi1'] = int((ok & (chi1 < 0.05)).sum())
    
    chi2 = d['sig_chi2']
    ok2 = det & np.isfinite(chi2) & (chi2 > 0)
    m['chi2'] = int((ok2 & (chi2 < 0.05)).sum())

    # Multi-messenger: sky area and fractional distance uncertainty
    with np.errstate(divide='ignore', invalid='ignore'):
        frac_dL = d['sig_dL'] / d['dL']

    sky_ok = det & np.isfinite(sky) & (sky > 0)
    dL_ok = det & np.isfinite(frac_dL) & (frac_dL > 0)

    m['sa_100'] = int((sky_ok & (sky < 100)).sum())
    m['sa_10'] = int((sky_ok & (sky < 10)).sum())
    m['sa_1'] = int((sky_ok & (sky < 1)).sum())
    m['dl10'] = int((dL_ok & (frac_dL < 0.1)).sum())
    
    m['sa10_frac'] = (sky_ok & (sky < 10)).sum() / m['num_det']
    m['sa1_frac'] = (sky_ok & (sky < 1)).sum() / m['num_det']
    
    #calculate horizon distance for given detector
    rad_100 = radio_dist(radio_rms[3], obj_type)
    rad_10 = radio_dist(radio_rms[4], obj_type)
    rad_1 = radio_dist(radio_rms[1], obj_type)
    
    rad100_detected = int((sky_ok & (sky < 100) & (d['dL'] < rad_100)).sum())
    rad10_detected = int((sky_ok & (sky < 10) & (d['dL'] < rad_10)).sum())
    rad1_detected = int((sky_ok & (sky < 1) & (d['dL'] < rad_1)).sum())
    
    m['radio_100'] = rad100_detected
    m['radio_10'] = rad10_detected
    m['radio_1'] = rad1_detected
    
    
    gamma_100 = gamma_dist(obj_type, 'fermi', 1)
    gamma_10 = gamma_dist(obj_type, 'fermi', 1)
    gamma_1 = gamma_dist(obj_type, 'fermi', 1)
    
    gamma100_detected = int((sky_ok & (sky < 100) & (d['dL'] < gamma_100)).sum())
    gamma10_detected = int((sky_ok & (sky < 10) & (d['dL'] < gamma_10)).sum())
    gamma1_detected = int((sky_ok & (sky < 1) & (d['dL'] < gamma_1)).sum())
    
    m['gamma_100'] = gamma100_detected
    m['gamma_10'] = gamma10_detected
    m['gamma_1'] = gamma1_detected
    
    
    opt_100 = optical_dist(obj_type)
    opt_10 = optical_dist(obj_type)
    opt_1 = optical_dist(obj_type)
    
    opt100_detected = int((sky_ok & (sky < 100) & (d['dL'] < opt_100)).sum())
    opt10_detected = int((sky_ok & (sky < 10) & (d['dL'] < opt_10)).sum())
    opt1_detected = int((sky_ok & (sky < 1) & (d['dL'] < opt_1)).sum())

    m['opt_100'] = opt100_detected
    m['opt_10'] = opt10_detected
    m['opt_1'] = opt1_detected
    
    
    xray_100 = xray_dist(obj_type, 100)
    xray_10 = xray_dist(obj_type, 10)
    xray_1 = xray_dist(obj_type, 1)
    
    xray100_detected = int((sky_ok & (sky < 100) & (d['dL'] < xray_100)).sum())
    xray10_detected = int((sky_ok & (sky < 10) & (d['dL'] < xray_10)).sum())
    xray1_detected = int((sky_ok & (sky < 1) & (d['dL'] < xray_1)).sum())

    m['xray_100'] = xray100_detected
    m['xray_10'] = xray10_detected
    m['xray_1'] = xray1_detected
    
    
    ir_10 = ir_dist(obj_type, 10)
    ir_1 = ir_dist(obj_type, 1)
    
    ir10_detected = int((sky_ok & (sky < 10) & (d['dL'] < opt_10)).sum())
    ir1_detected = int((sky_ok & (sky < 1) & (d['dL'] < opt_1)).sum())

    m['ir_10'] = ir10_detected
    m['ir_1'] = ir1_detected

    return m


def cell_text(key, val):
    # Detection rate is in percentage, other rows are counts.
    if key == 'det_rate':
        if val >= 1: return f'{val:.0f}%'
        if val >= 0.01: return f'{val:.2f}%' # To avoid getting 0 for HLI
        return f'{val:.0e}%' if val > 0 else '0%'

    if val >= 1e4: return f'{val / 1000:.1f}k'
    if val >= 1e3: return f'{val / 1000:.1f}k'
    
    if val == 0: return '*'
    
    if key == 'sa10_frac': return f'{val:.2f}'
    if key == 'sa1_frac': return f'{val:.2f}'
    
    return f'{val:.0f}'


def cell_subtext(key, val, num_det, sa_val):
    """Secondary line shown under the main cell value."""
    if key == 'det_rate':
        # under the percentage, show the raw detected-event count
        return f'{num_det:,}' if num_det else '0'

    if key.startswith('sa_'):
        # GW Localized rows: no subtext
        return ''

    # everything else (gamma_*, x_*, IR_*, opt_*, radio_*) is shown
    # as a % of the GW-localized count at the same threshold
    if not sa_val:
        return ''
    pct = 100.0 * val / sa_val
    if pct <= 0:
        return '0%'
    if pct >= 1:
        return f'{pct:.0f}%'
    return f'{pct:.1f}%'


def get_cmap_for_key(key):
    """Pick a colormap based on the metric's instrument family."""
    if key == 'det_rate':
        return cmap_by_family['det_rate']
    
    # Match prefix before the underscore, e.g. 'gamma_10' -> 'gamma'
    prefix = key.split('_')[0]
    return cmap_by_family.get(prefix, plt.get_cmap('viridis'))  # fallback


def plot(nets, out_path, obj_type):
    # Setting columns and display geometry
    cols = columns()
    col_x = x_positions(cols)
    supers = spans(cols, 2)       # family brackets
    fmin_spans = spans(cols, 3)   # fmin sub-labels

    # Flatten the theme rows and record their span
    rows, row_spans, i0 = [], [], 0

    for theme, items in themes:
        for key, label in items:
            rows.append((theme, key, label))

        row_spans.append((theme, i0, i0 + len(items)))
        i0 += len(items)

    nrow, ncol = len(rows), len(cols)

    # Compute every network's metrics once, then fill the value grid.
    M = {}
    for col in cols:
        net = col[0]
        if net in nets: M[net] = metrics_for(nets[net], obj_type)
        else: print(f'WARNING: {net} not found in networks')

    values = np.zeros((nrow, ncol))
    for i, row in enumerate(rows):
        key = row[1]
        for j, col in enumerate(cols):
            net = col[0]
            if net in M:
                values[i, j] = M[net].get(key, 0)

                
    # Normalize every row's values relative to the FIRST column (reference network)
    # ref_value = values[0,0]   # shape (nrow, 1) -- keeps 2D for broadcasting

    # with np.errstate(divide='ignore', invalid='ignore'):
    #     norm_values = np.where(ref_value != 0, values / ref_value, 0.0)
    
    # Drawing rows bottom-to-top with some gaps.
    row_y, y = [0.0] * nrow, 0.0

    for i in range(nrow - 1, -1, -1):
        row_y[i] = y
        y += 1

        if i and rows[i][0] != rows[i - 1][0]: y += 0.4

    W = col_x[-1] + 1 if col_x else 1   # grid width in cell units
    H = max(row_y) + 1 if row_y else 1  # grid height in cell units

    fig, ax = plt.subplots(figsize=(18, 15))
    
    ax.set_aspect(0.9)
    
    
    # Draw cells one row at a time
    for i in range(nrow):
        key = rows[i][1]
        rv = values[i]
        cmap = get_cmap_for_key(key)
        
        # Color scale is chosen per row.
        if key == 'det_rate':
            norm = mcolors.Normalize(0, 100)
        elif rv.max() > 0:
            vmax = rv.max()
            pos = rv[rv > 0]
            vmin = max(pos.min() if pos.size else 1, 1)
            norm = (mcolors.LogNorm(vmin, vmax) if vmax > 10 * vmin
                else mcolors.Normalize(0, vmax))
        else:
            norm = mcolors.Normalize(0, 1)  # for whole row zero

        for j in range(ncol):
            # v = norm_values[i, j] if key == 'det_rate' else norm_values[i, j]
            v = values[i,j]
            color = cmap(norm(v)) if v > 0 else cmap(0.0)
            
            ax.add_patch(plt.Rectangle((row_y[i], col_x[j]), 1, 1,
                                       facecolor=color, edgecolor='white', lw=1.0))
            net = cols[j][0]
            num_det = M[net].get('num_det', 0) if net in M else 0

            # figure out the matching "GW Localized" value for this threshold
            suffix = key.split('_')[-1]         # '100', '10', or '1'
            sa_key = f'sa_{suffix}'
            sa_val = M[net].get(sa_key, 0) if net in M else 0

            text = cell_text(key, v)
            subtext = cell_subtext(key, v, num_det, sa_val)
            tc = text_color(color)

            if subtext:
                # two lines: main value up top, subtext below
                ax.text(row_y[i] + 0.5, col_x[j] + 0.32, text,
                        ha='center', va='center', color=tc, fontsize=12)
                ax.text(row_y[i] + 0.5, col_x[j] + 0.72, subtext,
                        ha='center', va='center', color=tc, fontsize=10, alpha=0.85)
            else:
                # single line: center it in the cell
                ax.text(row_y[i] + 0.5, col_x[j] + 0.5, text,
                        ha='center', va='center', color=tc, fontsize=12)

    # Family brackets and names
    for label, s, e in supers:
        xl, xr = col_x[s]+0.12, col_x[e - 1] + 0.88
        ax.plot([H - 20.3, H - 20.3], [xl, xr], color='black', lw=1.3)
        ax.text(H-20.3, 0.55 * (xl + xr), label, rotation=-45,
                ha='left', va='center', fontsize=11, fontweight='bold')

    # Sub-labels for fmins
#     for label, s, e in fmin_spans:
#         if not label:
#             continue

#         xl, xr = col_x[s], col_x[e - 1] + 1
#         ax.plot([H -11.9, H -11.9], [xl, xr], color='black', lw=1.3)
#         ax.text(H - 12.3, 0.5 * (xl + xr), label,
#                 ha='center', va='bottom', fontsize=9, style='italic', color='black')

    # Network labels to be displayed at the bottom
    for j, col in enumerate(cols):
       label = col[1]
       ax.text(20.5, col_x[j] + 0.55, label,
                ha='right', va='center', fontsize=10, rotation=0)

    # Theme names to be displayed on the left of the summary plot
    theme_x = -2.1

    for theme, s, e in row_spans:
        # y_mid = 0.6 * (row_y[s] + 2.2 + row_y[e - 1])
        # ax.text(y_mid, theme_x, theme, rotation=0,
        #         ha='left', va='center', fontsize=11, fontweight='bold', color='dimgray')
        
        x_left = row_y[s]              # left edge of the first row in this theme
        x_right = row_y[e - 1] + 1     # right edge of the last row (+1 for cell width)
        x_mid = (x_left + x_right) / 2
    
        ax.text(x_mid, theme_x, theme, rotation=0,
            ha='center', va='bottom', fontsize=11, fontweight='bold', color='dimgray')

    for i, row in enumerate(rows):
       label = row[2]
       ax.text(row_y[i]+0.2, -0.1, label, rotation=70, ha='center', va='bottom', fontsize=10)

        
    ax.set_ylim(W + 0.5, theme_x - 0.3)
    ax.set_xlim(H + 2.1 + 0.5, -4.5)
    
    ax.set_xticks([])
    ax.set_yticks([])

    for sp in ax.spines.values():
        sp.set_visible(False)

    # Display the catalog size and the detection threshold in the title.
    totals = sorted({d['n_total'] for d in nets.values()})
    cat = f'N = {totals[0]:,} events'

    # ax.set_title('Network Science Metrics for BBH', fontsize = 15, fontweight = 'bold', pad = 32)
    # ax.text(0.99, 0.5, f'1-year catalog: {cat}\n'
    #         f'Detection threshold: network SNR > {snr_th:g}',
    #         transform = ax.transAxes, ha = 'center', va='bottom', fontsize = 12)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight', dpi=400)
    print(f'Saved: {out_path}')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--networks_dir',
                    default=None)
    ap.add_argument('--out_path',
                    default=None)
    ap.add_argument('--obj_type',
                    default=None, help='')
    ap.add_argument('--name_map_csv', default=None,
                    help='Load externally-formatted networks using this CSV map.')
    args = ap.parse_args()

    print(f'Loading networks from {args.networks_dir}')
    if args.name_map_csv:
        nets = load_mapped_networks(args.networks_dir, args.name_map_csv)
    else:
        nets = load_networks(args.networks_dir)

    print(f'Loaded {len(nets)} networks')
    plot(nets, args.out_path, args.obj_type)


if __name__ == '__main__':
    main()
