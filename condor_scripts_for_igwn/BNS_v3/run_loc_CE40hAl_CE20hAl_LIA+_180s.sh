#!/bin/bash
echo "====== Contents of working dir ======"
ls -lh
echo "====== Trying to extract detectors.tar.gz ======"
mkdir detectors
tar -xvzf detectors.tar.gz -C detectors
echo "====== Updated contents of working dir ======"
ls -lh

EW_TIME=180

/cvmfs/software.igwn.org/conda/envs/igwn-py311/bin/python3 localize_pop_netws.py \
	--network-name CE40hAl_CE20hAl_LIA+ \
	--ifo-files CE40:detectors/ifos/CE40km_1p5MW_aLIGO_coat.ifo \
		 CE20:detectors/ifos/CE20km_1p5MW_aLIGO_coat.ifo \
		 LI:detectors/ifos/LIA+.ifo \
	--input-params-file pop_m_FP4_spin_NS_fref_5.0_z_MD_lmr_130_BNS_29K_samples_v3_z_0.5_10_years.h5 \
	--f-low $1 \
	--waveform-approximant IMRPhenomXAS_NRTidalv3 \
	--early-warning-time ${EW_TIME} \
	--ew-lookup-dir ew_time_freq_lookup/ \
	--out-dir ./BNS/${EW_TIME}s