from lal import MSUN_SI, G_SI, C_SI
import pycbc.conversions as convert
import numpy as np
from scipy.interpolate import interp1d
import logging

def chirp_time(total_mass, mass_ratio, freq):
        """
        Calculate chirp time of a binary starting at a frequency freq
        Based on Eq. 3.5 of https://arxiv.org/pdf/gr-qc/0509116
        
        Parameters
        ------------
        total_mass: float
            Total mass of the binary in solar masses
        mass_ratio: float
            Mass ratio of the binary (m1/m2)
        freq: float
            Starting frequency in Hz

        Returns
        ------------
        T_chirp: float
            Chirp time in seconds
        """
        eta = convert.eta_from_q(mass_ratio)
        M = total_mass * MSUN_SI
        G_M_by_c_cubed = G_SI * M / C_SI**3
        v_PN = (G_M_by_c_cubed * np.pi * freq)**(-1/3)

        T_chirp = (5 / (256 * eta)) * G_M_by_c_cubed * (
            v_PN**8 + 
            (743/252 + 11/3 * eta) * v_PN**6 -
            (32 * np.pi / 5) * v_PN**5 +
            (3058673/508032 + 5429/504 * eta + 617/72 * eta**2) * v_PN**4
        )
        return(T_chirp)

class EarlyWarning:
    def __init__(self, mass_1, mass_2, f_init=5, f_final=2048, df=0.1, fudge_length=1.1):
        """
        Class to calculate the frequency corresponding to a given early warning time
        Based on Eq. 3.5 of https://arxiv.org/pdf/gr-qc/0509116

        Parameters
        ------------
        mass_1: float
            Mass of the first object in solar masses
        mass_2: float
            Mass of the second object in solar masses
        f_init: float
            Initial frequency in Hz used for interpolation (Default: 5)
        f_final: float
            Final frequency in Hz used for interpolation (Default: 2048)
        df: float
            Frequency step size in Hz for interpolation (Default: 0.1)
        fudge_length: float
            Fudge factor multiplied to T_chirp to account for ringdown of 
            the signal when total signal duration is calculated (Default: 1.1)
        """
        self.mass_1 = mass_1
        self.mass_2 = mass_2
        self.total_mass = mass_1 + mass_2
        self.mass_ratio = mass_1 / mass_2
        self.f_init = f_init
        self.f_final = f_final
        self.df = df
        self.fudge_length = fudge_length

        self.f_vec = np.arange(self.f_init, self.f_final, self.df)
        self.signal_duration_vec = chirp_time(self.total_mass, self.mass_ratio, self.f_vec) * self.fudge_length
        self.f_vs_duration_interp = interp1d(self.signal_duration_vec, self.f_vec)

    def get_total_signal_duration(self, f_low):
        """
        Calculate the total signal duration from f_low to merger
        Based on Eq. 3.5 of https://arxiv.org/pdf/gr-qc/0509116
        
        Parameters
        ------------
        f_low: float
            Lower frequency limit in Hz

        Returns
        ------------
        total_duration: float
            Total signal duration in seconds from f_low to merger
        """
        total_duration = self.fudge_length * chirp_time(self.total_mass, self.mass_ratio, f_low)
        return(total_duration)

    def get_frequency_for_ew_time(self, ew_time):
        """
        Calculate the frequency corresponding to the early warning time
        Based on Eq. 3.5 of https://arxiv.org/pdf/gr-qc/0509116
        
        Parameters
        ------------
        ew_time: float
            Time before merger in seconds

        Returns
        ------------
        frequency: float
            Frequency in Hz at time before merger (ew_time)
        """
        try:
            frequency = self.f_vs_duration_interp(ew_time)
        except ValueError:
            logging.warning(f"Early warning time {ew_time} s is outside the range of interpolated values. \
                            Maximum interpolate signal duration is {self.signal_duration_vec[0]} s.\n\
                            (mass_1 = {self.mass_1}, mass_2 = {self.mass_2})\n\
                            Skipping this system (return 0)")
            return(0)

        return(frequency)