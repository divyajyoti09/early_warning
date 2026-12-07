EW_TIME=300
#POP_FILE="pop_m_FP4_spin_NS_fref_5.0_z_MD_lmr_130_BNS_29K_samples_v3_z_0.5_10_years.h5"
POP_FILE="pop_m_FP4_spin_NS_fref_5.0_z_MD_lmr_130_BNS_109K_samples_v2.h5"
#INJ_SAMPLER="injection_sampler_v3_z_0.5_10_years"
INJ_SAMPLER="injection_sampler_v2"

python localize_pop_netws.py \
	--network-name CE40hA+_ETD_LIA+ \
	--ifo-files CE40:../../../CBC/CE_STM_CBC/detectors/ifos/CE40km_1p5MW_Aplus_coat.ifo \
		ET:../../../CBC/CE_STM_CBC/detectors/ifos/ETD.ifo \
		LI:../../../CBC/CE_STM_CBC/detectors/ifos/LIA+.ifo \
	--input-params-file ../../../CBC/CE_STM_CBC/pop_models/stellar_mass/${INJ_SAMPLER}/${POP_FILE} \
	--f-low 10 \
	--waveform-approximant IMRPhenomXAS_NRTidalv3 \
	--early-warning-time ${EW_TIME} \
	--ew-lookup-dir ../../data/early_warning/ew_time_freq_lookup/
#	--test 10 \
#	--f-high 2048 \
#	--out-dir ../../data/early_warning/results/injection_sampler_v3_z_0.5_10_years/BNS/${EW_TIME}s/ #\


#EW_TIME=60
#
#python localize_pop_netws.py \
#	--network-name CE40hA+_ETD_LIA+ \
#	--ifo-files CE40:../../../CBC/CE_STM_CBC/detectors/ifos/CE40km_1p5MW_Aplus_coat.ifo \
#		ET:../../../CBC/CE_STM_CBC/detectors/ifos/ETD.ifo \
#		LI:../../../CBC/CE_STM_CBC/detectors/ifos/LIA+.ifo \
#	--input-params-file ../../../CBC/CE_STM_CBC/pop_models/stellar_mass/injection_sampler_v3_z_0.5_10_years/pop_m_FP4_spin_AGU_fref_5.0_z_MD_lmr_130_NSBH_12K_samples_v3_z_0.5_10_years.h5 \
#	--f-low 5 \
#	--waveform-approximant IMRPhenomNSBH \
#	--early-warning-time ${EW_TIME} \
#	--ew-lookup-dir ../../data/early_warning/ew_time_freq_lookup/ \
#	--out-dir ../../data/early_warning/results/injection_sampler_v3_z_0.5_10_years/BNS/${EW_TIME}s/ #\
