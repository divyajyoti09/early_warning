from __future__ import division
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import quad
from itertools import combinations

c = 3e8

class PSD:
    def __init__(self, psd_filename, prepend_points = [], append_points = [], is_asd = True):
        self.f_vals, self.psd_or_asd_vals = np.loadtxt(psd_filename, unpack = True)
        self.prepend_points = prepend_points
        self.append_points = append_points
        if is_asd:
            self.asd_vals = self.psd_or_asd_vals
            self.psd_vals = self.asd_vals**2
        else:
            self.psd_vals = self.psd_or_asd_vals
            self.asd_vals = np.sqrt(self.psd_vals)

        for point in self.prepend_points:
            self.f_vals = np.concatenate([np.array([point[0]]), self.f_vals])
            self.psd_vals = np.concatenate([np.array([point[1]]), self.psd_vals])
            
        for point in self.append_points:
            self.f_vals = np.concatenate([self.f_vals, np.array([point[0]])])
            self.psd_vals = np.concatenate([self.psd_vals, np.array([point[1]])])
    
        self.psd = interp1d(self.f_vals, self.psd_vals)
        

class COORDINATE:
    def __init__(self, direction, deg, minutes, seconds):
        self.direction = direction
        self.deg = deg
        self.minutes = minutes
        self.seconds = seconds
        

class DETECTOR:
    
    def __init__(self, label, radius, lattitude, longitude, psd):
        
        self.label = label
        self.radius = radius
        self.lattitude = lattitude
        self.longitude = longitude
        self.psd = psd
        
        if lattitude.direction == "North":
            self.theta_deg = 90 - self.degrees(self.lattitude)
        elif lattitude.direction == "South":
            self.theta_deg = 90 + self.degrees(self.lattitude)
        else:
            assert(lattitude.direction == "North" or lattitude.direction == "South"), "Check lattitude direction specified. Should be 'North' or 'South'."
        
        if longitude.direction == "East":
            self.phi_deg = self.degrees(self.longitude)
        if longitude.direction == "West":
            self.phi_deg = 360 - self.degrees(self.longitude)
        else:
            assert(longitude.direction == "East" or longitude.direction == "West"), "Check longitude direction specified. Should be 'East' or 'West'."
        
        self.position = self.pol_to_cart()
        
    def degrees(self, angle):
        return angle.deg + angle.minutes/60 + angle.seconds/3600
    
    def pol_to_cart(self):
        
        conv_fact = np.pi/180
        
        self.theta_rad = self.theta_deg*conv_fact
        self.phi_rad = self.phi_deg*conv_fact
        
        x = self.radius*np.sin(self.theta_rad)*np.cos(self.phi_rad)
        y = self.radius*np.sin(self.theta_rad)*np.sin(self.phi_rad)
        z = self.radius*np.cos(self.theta_rad)
        
        return np.array([x, y, z])
    
    def snr_integrand(self, f, signal_int):
        return signal_int(f)/self.psd.psd(f)
        
    def snr(self, fmin, fmax, signal_int, dist_scaling):
        x = np.linspace(fmin, fmax, 10000)
        y = self.snr_integrand(x, signal_int)
        return dist_scaling*np.sqrt(4*np.trapz(y, x))

    def f_moment_integrand(self, f, n, signal_int):
        return self.snr_integrand(f, signal_int)*f**n
    
    def f_moment(self, n, fmin, fmax, dist_scaling, signal_int):
        x = np.linspace(fmin, fmax, 10000)
        y = self.f_moment_integrand(x, n, signal_int)        
        return dist_scaling**2*(4*np.trapz(y, x))
    
    # def sigma_f(self, fmin, fmax, snr_val, dist_scaling, signal_int):
    #     return np.sqrt((1/snr_val**2)*self.f_moment(2, fmin, fmax, dist_scaling, signal_int)-
    #                    (1/snr_val**4)*(self.f_moment(1, fmin, fmax, dist_scaling, signal_int))**2)

    def sigma_f(self, fmin, fmax, snr_val, dist_scaling, signal_int):
            return np.sqrt((1/snr_val**2)*self.f_moment(2, fmin, fmax, dist_scaling, signal_int))
    
    def snr_sigma_f_t(self, fmin, fmax, dist_scaling, signal_int):
        snr_val = self.snr(fmin, fmax, signal_int, dist_scaling)
        sigma_f_val = self.sigma_f(fmin, fmax, snr_val, dist_scaling, signal_int)
        sigma_t_val = 1/(2*np.pi*snr_val*sigma_f_val)
        return snr_val, sigma_f_val, sigma_t_val
    
    
class DETECTOR_PAIR:
    def __init__(self, detector_i, detector_j):
        self.detector_i = detector_i
        self.detector_j = detector_j
        self.R_ij = self.time_separation_vector()
        self.D_ij = self.time_separation_matrix()
        
        
    def time_separation_vector(self):
        return (self.detector_j.position - self.detector_i.position)/c
    
    def time_separation_matrix(self):
        return np.outer(self.R_ij, self.R_ij)
    
    
def fisher_matrix(fmin, fmax, dist_scaling, signal_int, detectors):
    indices = range(len(detectors))
    pairs = list(combinations(indices, r=2))
    
    snr_list = []
    sigma_f_list = []
    sigma_t_list = []
    
    for detector in detectors:
        snr, sigma_f, sigma_t = detector.snr_sigma_f_t(fmin, fmax, dist_scaling, signal_int[detector.label])
        snr_list.append(snr)
        sigma_f_list.append(sigma_f)
        sigma_t_list.append(sigma_t)
    
    snr_vec = np.array(snr_list) # Z in the paper
    sigma_f_vec = np.array(sigma_f_list)
    sigma_t_vec = np.array(sigma_t_list)
    
    prefactor = 1/np.sum(sigma_t_vec**(-2))
    D_sum = np.zeros((3, 3))

    for pair in pairs:
        if pair[0] != pair[1]:
            detector_pair = DETECTOR_PAIR(detectors[pair[0]], detectors[pair[1]])
            D_sum += detector_pair.D_ij/(sigma_t_vec[pair[0]]**2*sigma_t_vec[pair[1]]**2) # Multiply detector_pair with cc line 168 in SimplePE
    
    return snr_vec, sigma_f_vec, sigma_t_vec, prefactor*D_sum

def hftotal(f_orb_start, f_orb_end, 
            f_p, hp_real, hp_imag, 
            f_c, hc_real, hc_imag,
            F_p, F_c):
    
    hpf = {}
    hpf_tot = 0
    
    hcf = {}
    hcf_tot = 0
        
    for key in hp_real.keys():

        hpf[key] = hp_real[key] + 1j*hp_imag[key]
        m = float(key[1]) 
        hpf[key][(f_p[key] <= m*f_orb_start)+(f_p[key] >= m*f_orb_end)] = 0
        hpf_tot = hpf_tot + hpf[key]
        

        hcf[key] = hc_real[key] + 1j*hc_imag[key]
        m = float(key[1]) 
        hcf[key][(f_c[key] <= m*f_orb_start)+(f_c[key] >= m*f_orb_end)] = 0
        hcf_tot = hcf_tot + hcf[key]

        
    hpf_22_sq = abs(hpf["22"])**2
    hpf_tot_sq = abs(hpf_tot)**2

    hcf_22_sq = abs(hcf["22"])**2
    hcf_tot_sq = abs(hcf_tot)**2
    
    hf_tot = F_p*hpf_tot + F_c*hcf_tot
    hf_22 = F_p*hpf["22"] + F_c*hcf["22"]
    hf_22_sq = abs(hf_22)**2
    hf_tot_sq = abs(hf_tot)**2
    
    hf_22_tot = abs(np.conjugate(hf_22)*hf_tot + hf_22*np.conjugate(hf_tot))/2.
    
    return hpf_22_sq, hpf_tot_sq, hcf_22_sq, hcf_tot_sq, hf_22_sq, hf_tot_sq, hf_22_tot


def pol_to_cart(radius, theta_deg, phi_deg):

    conv_fact = np.pi/180

    theta_rad = theta_deg*conv_fact
    phi_rad = phi_deg*conv_fact

    x = radius*np.sin(theta_rad)*np.cos(phi_rad)
    y = radius*np.sin(theta_rad)*np.sin(phi_rad)
    z = radius*np.cos(theta_rad)
    
    return np.array([x, y, z])

def projection_matrix(r_vec):
    I = np.identity(3, dtype = float)
    r_matrix = np.outer(r_vec, r_vec)
    return I - r_matrix

def fisher_matrix_projected(M, P):
    return np.linalg.multi_dot([P, M, P])

def skyarea(M_projected, conf_int):
    eigenvals, eigenvecs = np.linalg.eig(M_projected)
    eigenvals = np.sort(eigenvals)
    sigma3, sigma2, sigma1 = (np.sqrt(eigenvals))**(-1)
    return 2*np.pi*sigma1*sigma2*np.log(1/(1 - conf_int))*((180/np.pi)**2)
