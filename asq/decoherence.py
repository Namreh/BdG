'''
---------------------------------------------------------------------------------------------------------------------------------------
Reproduction of decoherence calculation results found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
#Importing libraries
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
plt.style.use('../style.mplstyle')
from tqdm import tqdm
from asq import Hamiltonian, TelegraphNoise, tauz, sigmaz
from scipy.optimize import curve_fit

#Defining needed matrices and constants
etaz = np.array([[1, 0], [0, -1]]) #Pauli matrix in qubit basis space
hbar = sp.constants.hbar #Planck's constant
ev = sp.constants.electron_volt #Electron volt

#Exponential to fit
def exp_decay(t, T2, k, eps, lam): #following form in paper
    return eps*np.exp(-(t/T2)**k) + lam

def find_T2(tau_values, rho_01_average):
    popt, _ = curve_fit(exp_decay, tau_values, np.abs(rho_01_average), p0=[1e-9, 1.0, 0.5, 0.0], maxfev=30000)
    T2 = popt[0] #Extracting T2 from the fit parameters

    return T2


#%%
'''
--------------------------------------------------------
REPRODUCING FIGURE 5 FROM THE PAPER BELOW HERE.
RAMSEY AND HAHN ECHO EXPERIMENT FOR R=0.0 AND R=0.03 
WITH CHARGE AND SPIN FLUCTUATORS SEPERATELY.
--------------------------------------------------------
'''
#Parameters of the system
t = 1.0 * ev            #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -2.01*t            #Chemical potential. Here different from printed paper to work
mu_prime = 1e-2*t       #Second band chemical potential
M = 1000                #Number of sites for left and right
L = 300                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength
Bz = 0.0                #Zeeman field

#Simulation parameters
Nt = 100 #number of fluctuators
tau = 1e-8 #Time of free evolution max
charge_operator = tauz
spin_operator = sigmaz@tauz
lf = 10 * 10**6 #Lower frequency cutoff in Hz
hf = 1e9 #Upper frequency cutoff in Hz -> should be 1e2*lf
dt = 1/(hf*10) #Time step for simulation
A_q = 4e12 #F in paper
A_s = 200e9 #200GHz
Y = 500 #number of simulations to run
N_e = 21 #Number of taus to simulate for in Hahn echo

phi_values = np.linspace(1e-1, np.pi-1e-1, 21) #Varying phi from 0 to 2pi
t_values = np.arange(0, tau, dt) #Time values for the simulation

#%%
'''
Varying phi and calculating T2 in Ramsey experiment for r=0.0
'''

print("Performing Ramsey experiment simulation for r=0.0:")

r = 0.00 #Reflection coefficient of interfaces

T2R_charge_pure_phi = [] #Ramsey decoherence times for charge noise
T2R_spin_pure_phi = [] #Ramsey decoherence times for spin noise
charge_diffs_pure = [] #List storing charge differences for each phi
spin_diffs_pure = [] #List storing spin differences for each phi
for phi in tqdm(phi_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize()

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states TODO: find out what to do with degenerate states
    state_0 = eigenstates[:, 0]
    energy_0 = eigenvalues[0]
    state_1 = eigenstates[:, 1]
    energy_1 = eigenvalues[1]

    #Calculating difference in charge and spin between the two states
    charge_diff = 0
    spin_diff = 0
    for site in range(N): #loop over sites
        site_state_0 = state_0[8*site:8*(site+1)]
        site_state_1 = state_1[8*site:8*(site+1)]
        charge_exp_0 = np.real(np.vdot(site_state_0, tauz @ site_state_0))
        charge_exp_1 = np.real(np.vdot(site_state_1, tauz @ site_state_1))
        spin_exp_0 = np.real(np.vdot(site_state_0, sigmaz @ tauz @ site_state_0))
        spin_exp_1 = np.real(np.vdot(site_state_1, sigmaz @ tauz @ site_state_1))

        charge_diff += (charge_exp_1 - charge_exp_0)**2
        spin_diff += (spin_exp_1 - spin_exp_0)**2

    charge_diff = np.sqrt(charge_diff) #as in paper
    spin_diff = np.sqrt(spin_diff) #as in paper

    omegaq = (energy_0 - energy_1)/(2*hbar) #Qubit frequency in energy

    rho_01_q_average = np.zeros(len(t_values), dtype=np.complex128) #Array to store the average off diagonal element of density matrix
    rho_01_s_average = np.zeros(len(t_values), dtype=np.complex128) #Same for spin noise

    #performing 500 runs to get an average decoherence time
    for run in range(Y):
        #Initial states of the qubit system
        state_q = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 
        state_s = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 

        tn_q = TelegraphNoise(A_q, charge_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise
        tn_s = TelegraphNoise(A_s, spin_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise

        phase_q = 0.0 #integral phase in time evolution operator
        phase_s = 0.0 #integral phase in time evolution operator
        for i, _ in enumerate(t_values):
            rho_01_q_average[i] += 0.5*np.exp(-2j*phase_q) #Adding to the average
            rho_01_s_average[i] += 0.5*np.exp(-2j*phase_s) #Adding to the average

            #Time evolving the system:
            tn_q.update_fluctuators(dt) #updating the fluctuators
            tn_s.update_fluctuators(dt) #updating the fluctuators

            #Attempting here a more efficient calculation of time evolution
            F = tn_q.F() #calculating F(t) as in paper
            phase_q += (omegaq + F)*dt #integrate up the phase

            F = tn_s.F()
            phase_s += (omegaq + F)*dt #integrate up the phase

            #NOTE: OLD VERSION HERE
            #adding the off diagonal element of the density matrix
            # rho_01_q = np.outer(state_q, state_q.conj())[0, 1]
            # rho_01_s = np.outer(state_s, state_s.conj())[0, 1]
            #F = tn_q.F() #calculating F(t) as in paper
            # H = (omegaq + F)*etaz #effective Hamiltonian
            # state_q = sp.linalg.expm(-1j*H*dt) @ state_q #Evolving the state

            # F = tn_s.F() #calculating F(t) as in paper
            # H = (omegaq + F)*etaz #effective Hamiltonian
            # state_s = sp.linalg.expm(-1j*H*dt) @ state_s #Evolving the state

    #averaging over the runs
    rho_01_q_average /= Y
    rho_01_s_average /= Y

    #Fitting to the exponential decay function
    T2 = find_T2(t_values, rho_01_q_average) #Extracting T2 from the fit parameters
    T2R_charge_pure_phi.append(T2) #Adding to list of T2 values for each phi

    #same for spin
    T2 = find_T2(t_values, rho_01_s_average) #Extracting T2 from the fit parameters
    T2R_spin_pure_phi.append(T2) #Adding to list of T2

    charge_diffs_pure.append(charge_diff)
    spin_diffs_pure.append(spin_diff)

#%%
'''
Varying phi and calculating T2 in Ramsey experiment for r=0.03
'''

print("Performing Ramsey experiment simulation for r=0.03:")

r = 0.03 #Reflection coefficient of interfaces

T2R_charge_impure_phi = [] #Ramsey decoherence times for charge noise
T2R_spin_impure_phi = [] #Ramsey decoherence times for spin noise
charge_diffs_impure = [] #List storing charge differences for each phi
spin_diffs_impure = [] #List storing spin differences for each phi
for phi in tqdm(phi_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize()

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]
    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states TODO: find out what to do with degenerate states
    state_0 = eigenstates[:, 0]
    energy_0 = eigenvalues[0]
    state_1 = eigenstates[:, 1]
    energy_1 = eigenvalues[1]

    #Calculating difference in charge and spin between the two states
    charge_diff = 0
    spin_diff = 0
    for site in range(N): #loop over sites
        site_state_0 = state_0[8*site:8*(site+1)]
        site_state_1 = state_1[8*site:8*(site+1)]
        charge_exp_0 = np.real(np.vdot(site_state_0, tauz @ site_state_0))
        charge_exp_1 = np.real(np.vdot(site_state_1, tauz @ site_state_1))
        spin_exp_0 = np.real(np.vdot(site_state_0, sigmaz @ tauz @ site_state_0))
        spin_exp_1 = np.real(np.vdot(site_state_1, sigmaz @ tauz @ site_state_1))

        charge_diff += (charge_exp_1 - charge_exp_0)**2
        spin_diff += (spin_exp_1 - spin_exp_0)**2

    charge_diff = np.sqrt(charge_diff) #as in paper
    spin_diff = np.sqrt(spin_diff) #as in paper

    omegaq = (energy_0 - energy_1)/(2*hbar) #Qubit frequency in energy

    rho_01_q_average = np.zeros(len(t_values), dtype=np.complex128) #Array to store the average off diagonal element of density matrix
    rho_01_s_average = np.zeros(len(t_values), dtype=np.complex128) #Same for spin noise

    #performing 500 runs to get an average decoherence time
    for run in range(Y):
        #Initial states of the qubit system
        state_q = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 
        state_s = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 

        tn_q = TelegraphNoise(A_q, charge_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise
        tn_s = TelegraphNoise(A_s, spin_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise

        phase_q = 0.0 #integral phase in time evolution operator
        phase_s = 0.0 #integral phase in time evolution operator
        for i, _ in enumerate(t_values):
            rho_01_q_average[i] += 0.5*np.exp(-2j*phase_q) #Adding to the average
            rho_01_s_average[i] += 0.5*np.exp(-2j*phase_s) #Adding to the average

            #Time evolving the system
            tn_q.update_fluctuators(dt)
            tn_s.update_fluctuators(dt)

            #Attempting here a more efficient calculation of time evolution
            F = tn_q.F() #calculating F(t) as in paper
            phase_q += (omegaq + F)*dt #integrate up the phase

            F = tn_s.F()
            phase_s += (omegaq + F)*dt #integrate up the phase

    #averaging over the runs
    rho_01_q_average /= Y
    rho_01_s_average /= Y

    #Fitting to the exponential decay function
    T2 = find_T2(t_values, rho_01_q_average) #Extracting T2 from the fit parameters
    T2R_charge_impure_phi.append(T2) #Adding to list of T2 values for each phi

    #same for spin
    T2 = find_T2(t_values, rho_01_s_average) #Extracting T2 from the fit parameters
    T2R_spin_impure_phi.append(T2) #Adding to list of T2

    charge_diffs_impure.append(charge_diff)
    spin_diffs_impure.append(spin_diff)

#%%
'''
Varying phi and calculating T2 in Hahn echo experiment for r=0.0
'''

print("Performing Hahn echo experiment simulation for r=0.00:")

r = 0.00 #Reflection coefficient of interfaces

T2E_charge_pure_phi = [] #Hahn echo decoherence times for charge noise
T2E_spin_pure_phi = [] #Hahn echo decoherence times for spin noise
charge_diffs_pure = [] #List storing charge differences for each phi
spin_diffs_pure = [] #List storing spin differences for each phi
for phi in tqdm(phi_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize()

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states TODO: find out what to do with degenerate states
    state_0 = eigenstates[:, 0]
    energy_0 = eigenvalues[0]
    state_1 = eigenstates[:, 1]
    energy_1 = eigenvalues[1]

    #Calculating difference in charge and spin between the two states
    charge_diff = 0
    spin_diff = 0
    for site in range(N): #loop over sites
        site_state_0 = state_0[8*site:8*(site+1)]
        site_state_1 = state_1[8*site:8*(site+1)]
        charge_exp_0 = np.real(np.vdot(site_state_0, tauz @ site_state_0))
        charge_exp_1 = np.real(np.vdot(site_state_1, tauz @ site_state_1))
        spin_exp_0 = np.real(np.vdot(site_state_0, sigmaz @ tauz @ site_state_0))
        spin_exp_1 = np.real(np.vdot(site_state_1, sigmaz @ tauz @ site_state_1))

        charge_diff += (charge_exp_1 - charge_exp_0)**2
        spin_diff += (spin_exp_1 - spin_exp_0)**2

    charge_diff = np.sqrt(charge_diff) #as in paper
    spin_diff = np.sqrt(spin_diff) #as in paper

    omegaq = (energy_0 - energy_1)/(2*hbar) #Qubit frequency in energy

    variable_taus = np.linspace(0, tau, N_e)

    rho_01_q_average = np.zeros(len(variable_taus), dtype=np.complex128) #Array to store the average off diagonal element of density matrix
    rho_01_s_average = np.zeros(len(variable_taus), dtype=np.complex128) #Same for spin noise

    rho_01_q_average[0] = Y*0.5 #inital off diagonal element
    rho_01_s_average[0] = Y*0.5 #inital off diagonal element

    for l, variable_tau in enumerate(variable_taus[1:]):
        t_values_echo = np.arange(0, variable_tau, dt) #Time values for the simulation
        #performing 500 runs to get an average decoherence time
        for run in range(Y):
            #Initial states of the qubit system
            state_q = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 
            state_s = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 

            tn_q = TelegraphNoise(A_q, charge_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise
            tn_s = TelegraphNoise(A_s, spin_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise

            phase_q = 0.0 #integral phase in time evolution operator
            phase_s = 0.0 #integral phase in time evolution operator
            y = 1 #Variable to flip sign of phase after pi pulse
            for i, _ in enumerate(t_values_echo):
                #Time evolving the system:
                tn_q.update_fluctuators(dt) #updating the fluctuators
                tn_s.update_fluctuators(dt) #updating the fluctuators

                #Check if halfway through evolution, apply pi pulse
                if i == len(t_values_echo)//2:
                    y = -1 #Flipping the sign of the phase after pi pulse

                F = tn_q.F() #calculating F(t) as in paper
                phase_q += y*(omegaq + F)*dt #integrate up the phase

                F = tn_s.F() #calculating F(t) as in paper
                phase_s += y*(omegaq + F)*dt #integrate up the phase

            #Adding the resulting off diagonal elements.
            rho_01_q_average[l+1] += 0.5*np.exp(-2j*phase_q)
            rho_01_s_average[l+1] += 0.5*np.exp(-2j*phase_s)

    #Averaging over the runs
    rho_01_q_average /= Y
    rho_01_s_average /= Y

    #Fitting to the exponential decay function
    T2 = find_T2(t_values, rho_01_q_average) #Extracting T2 from the fit parameters
    T2E_charge_pure_phi.append(T2) #Adding to list of T2 values for each phi

    #Same for spin
    T2 = find_T2(t_values, rho_01_s_average) #Extracting T2 from the fit parameters
    T2E_spin_pure_phi.append(T2) #Adding to list of T2 values for each phi

    charge_diffs_pure.append(charge_diff)
    spin_diffs_pure.append(spin_diff)

#%%
'''
Varying phi and calculating T2 in Hahn echo experiment for r=0.03
'''

print("Performing Hahn echo experiment simulation for r=0.03:")

r = 0.03 #Reflection coefficient of interfaces

T2E_charge_impure_phi = [] #Hahn echo decoherence times for charge noise
T2E_spin_impure_phi = [] #Hahn echo decoherence times for spin noise
charge_diffs_impure = [] #List storing charge differences for each phi
spin_diffs_impure = [] #List storing spin differences for each phi
for phi in tqdm(phi_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize()

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states TODO: find out what to do with degenerate states
    state_0 = eigenstates[:, 0]
    energy_0 = eigenvalues[0]
    state_1 = eigenstates[:, 1]
    energy_1 = eigenvalues[1]

    #Calculating difference in charge and spin between the two states
    charge_diff = 0
    spin_diff = 0
    for site in range(N): #loop over sites
        site_state_0 = state_0[8*site:8*(site+1)]
        site_state_1 = state_1[8*site:8*(site+1)]
        charge_exp_0 = np.real(np.vdot(site_state_0, tauz @ site_state_0))
        charge_exp_1 = np.real(np.vdot(site_state_1, tauz @ site_state_1))
        spin_exp_0 = np.real(np.vdot(site_state_0, sigmaz @ tauz @ site_state_0))
        spin_exp_1 = np.real(np.vdot(site_state_1, sigmaz @ tauz @ site_state_1))

        charge_diff += (charge_exp_1 - charge_exp_0)**2
        spin_diff += (spin_exp_1 - spin_exp_0)**2

    charge_diff = np.sqrt(charge_diff) #as in paper
    spin_diff = np.sqrt(spin_diff) #as in paper

    omegaq = (energy_0 - energy_1)/(2*hbar) #Qubit frequency in energy

    variable_taus = np.linspace(0, tau, N_e)

    rho_01_q_average = np.zeros(len(variable_taus), dtype=np.complex128) #Array to store the average off diagonal element of density matrix
    rho_01_s_average = np.zeros(len(variable_taus), dtype=np.complex128) #Same for spin noise

    rho_01_q_average[0] = Y*0.5 #inital off diagonal element
    rho_01_s_average[0] = Y*0.5 #inital off

    for l, variable_tau in enumerate(variable_taus[1:]):
        t_values_echo = np.arange(0, variable_tau, dt) #Time values for the simulation
        #performing 500 runs to get an average decoherence time
        for run in range(Y):
            #Initial states of the qubit system
            state_q = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 
            state_s = np.array([1, 1], dtype=np.complex128)/np.sqrt(2) 

            tn_q = TelegraphNoise(A_q, charge_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise
            tn_s = TelegraphNoise(A_s, spin_operator, N, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise

            phase_q = 0.0 #integral phase in time evolution operator
            phase_s = 0.0 #integral phase in time evolution operator
            y = 1 #Variable to flip sign of phase after pi pulse
            for i, _ in enumerate(t_values_echo):
                #Time evolving the system:
                tn_q.update_fluctuators(dt) #updating the fluctuators
                tn_s.update_fluctuators(dt) #updating the fluctuators

                #Check if halfway through evolution, apply pi pulse
                if i == len(t_values_echo)//2:
                    y = -1 #Flipping the sign of the phase after pi pulse

                F = tn_q.F() #calculating F(t) as in paper
                phase_q += y*(omegaq + F)*dt #integrate up the phase

                F = tn_s.F() #calculating F(t) as in paper
                phase_s += y*(omegaq + F)*dt #integrate up the phase

            #Adding the resulting off diagonal elements.
            rho_01_q_average[l+1] += 0.5*np.exp(-2j*phase_q)
            rho_01_s_average[l+1] += 0.5*np.exp(-2j*phase_s)

    #averaging over the runs
    rho_01_q_average /= Y
    rho_01_s_average /= Y

    #Fitting to the exponential decay function
    T2 = find_T2(t_values, rho_01_q_average) #Extracting T2 from the fit parameters
    T2E_charge_impure_phi.append(T2) #Adding to list of T2 values for each phi

    #same for spin
    T2 = find_T2(t_values, rho_01_s_average) #Extracting T2 from the fit parameters
    T2E_spin_impure_phi.append(T2) #Adding to list of T2

    charge_diffs_impure.append(charge_diff)
    spin_diffs_impure.append(spin_diff)

# %%
'''
Plotting the results, i.e. Figure 5 from the paper.
'''
plt.figure(figsize=(8, 4))
inverse_T2R_pure = 1/np.array(T2R_charge_pure_phi) * 1e-9 #Converting to ns^-1
inverse_T2R_impure = 1/np.array(T2R_charge_impure_phi) * 1e-9 #Converting to ns^-1
inverse_T2E_pure = 1/np.array(T2E_charge_pure_phi) * 1e-9 #Converting to ns^-1
inverse_T2E_impure = 1/np.array(T2E_charge_impure_phi) * 1e-9 #Converting to ns^-1

plt.scatter(phi_values, np.array(inverse_T2R_pure), marker='o', facecolors='none', edgecolors='tab:blue')
plt.scatter(phi_values, np.array(inverse_T2R_impure), marker='o', color='tab:blue')
plt.scatter(phi_values, np.array(inverse_T2E_pure), marker='s', facecolors='none', edgecolors='tab:orange')
plt.scatter(phi_values, np.array(inverse_T2E_impure), marker='s', color='tab:orange')

plt.plot(phi_values, np.array(charge_diffs_pure)*(np.max(inverse_T2R_pure)/np.max(charge_diffs_pure)), linestyle='--', color='tab:blue')
plt.plot(phi_values, np.array(charge_diffs_impure)*(np.max(inverse_T2R_impure)/np.max(charge_diffs_impure)), linestyle='-', color='tab:blue')
plt.xlabel(r'$\Phi$')
plt.ylabel(r'$1/T_2 \; [ns^{-1}]$')
plt.xticks([0, np.pi], [r'$0$', r'$\pi$'])
plt.grid()
plt.show()

plt.figure(figsize=(8, 4))
inverse_T2R_pure = 1/np.array(T2R_spin_pure_phi) * 1e-9 #Converting to ns^-1
inverse_T2R_impure = 1/np.array(T2R_spin_impure_phi) * 1e-9 #Converting to ns^-1
inverse_T2E_pure = 1/np.array(T2E_spin_pure_phi) * 1e-9 #Converting to ns^-1
inverse_T2E_impure = 1/np.array(T2E_spin_impure_phi) * 1e-9 #Converting to ns^-1

plt.scatter(phi_values, np.array(inverse_T2R_pure), marker='o', facecolors='none', edgecolors='tab:blue')
plt.scatter(phi_values, np.array(inverse_T2R_impure), marker='o', color='tab:blue')
plt.scatter(phi_values, np.array(inverse_T2E_pure), marker='s', facecolors='none', edgecolors='tab:orange')
plt.scatter(phi_values, np.array(inverse_T2E_impure), marker='s', color='tab:orange')

plt.plot(phi_values, np.array(spin_diffs_pure)*(np.max(inverse_T2R_pure)/np.max(spin_diffs_pure)), linestyle='--', color='tab:blue')
plt.plot(phi_values, np.array(spin_diffs_impure)*(np.max(inverse_T2R_impure)/np.max(spin_diffs_impure)), linestyle='-', color='tab:blue')
plt.xlabel(r'$\Phi$')
plt.ylabel(r'$1/T_2 \; [ns^{-1}]$')
plt.xticks([0, np.pi], [r'$0$', r'$\pi$'])
plt.grid()
plt.show()
# %%
