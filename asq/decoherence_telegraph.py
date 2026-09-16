'''
---------------------------------------------------------------------------------------------------------------------------------------
Reproduction of telegraph noise decoherence calculation results found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
#Importing libraries
import numpy as np
np.random.seed(42)#meaning of life
import scipy as sp
import matplotlib.pyplot as plt
plt.style.use('../style.mplstyle')
from tqdm import tqdm
from asq import Hamiltonian, TelegraphNoise, tauz, sigmaz, spin_expectation, charge_expectation
from scipy.optimize import curve_fit
#Defining needed matrices and constants
etaz = np.array([[1, 0], [0, -1]]) #Pauli matrix in qubit basis space
hbar = sp.constants.hbar #Planck's constant reduced
h = sp.constants.h #Planck's constant
ev = sp.constants.electron_volt #Electron volt

#Exponential to fit
def exp_decay(t, T2, k, eps, lam): #following form in paper
    return eps*np.exp(-(t/T2)**k) + lam

def find_T2(tau_values, rho_01_average):
    popt, _ = curve_fit(exp_decay, tau_values, np.abs(rho_01_average), p0=[1e-9, 1.0, 0.5, 0.0], maxfev=30000)
    T2 = popt[0] #Extracting T2 from the fit parameters

    return T2

def simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e):
    '''
    Function that performs Y realizations of telegraph noise evolutions of a qubit system defined as an inital superposition between state_0 and state_1. The function returns the decoherence times for Ramsey and Hahn echo experiments for both charge and spin noise.

    Parameters:
        state_0: Eigenstate of the qubit system corresponding to energy0
        state_1: Eigenstate of the qubit system corresponding to energy1
        A_q: Amplitude of charge noise
        A_s: Amplitude of spin noise
        charge_operator: Operator corresponding to charge noise
        spin_operator: Operator corresponding to spin noise
        N: Number of sites in the system
        Nt: Number of fluctuators
        lf: Lower frequency cutoff for telegraph noise
        hf: Upper frequency cutoff for telegraph noise
        Y: Number of realizations to perform
        tau: Maximum time for free evolution
        t_values: Array of time values for the simulation, ends at tau.
        N_e: Number of taus to simulate for in Hahn echo
    Returns:
        T2R_q: Decoherence time for Ramsey experiment with charge noise
        T2R_s: Decoherence time for Ramsey experiment with spin noise
        T2E_q: Decoherence time for Hahn echo experiment with charge noise
        T2E_s: Decoherence time for Hahn echo experiment with spin noise
    '''

    dt = t_values[1] - t_values[0] #Time step for simulation

    phase_change_q_matrix = np.zeros((Y, len(t_values)), dtype=np.complex128) #Matrix of size (Y, len(t_values)) storing change in phase
    phase_change_s_matrix = np.zeros((Y, len(t_values)), dtype=np.complex128) #Matrix of size (Y, len(t_values)) storing change in phase

    #performing 500 runs to get an average decoherence time
    for run in range(Y):
        tn_q = TelegraphNoise(A_q, charge_operator, L, M, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise
        tn_s = TelegraphNoise(A_s, spin_operator, L, M, Nt, lf, hf, state_0, state_1) #Defining the telegraph noise

        phase_change_q = 0.0 
        phase_change_s = 0.0
        for i, _ in enumerate(t_values):
            #saving the change in phase for each run and time step
            phase_change_q_matrix[run, i] = phase_change_q
            phase_change_s_matrix[run, i] = phase_change_s

            #Time evolving the system:
            tn_q.update_fluctuators(dt) #updating the fluctuators
            tn_s.update_fluctuators(dt) #updating the fluctuators

            #Attempting here a more efficient calculation of time evolution
            F = tn_q.F() #calculating F(t) as in paper
            phase_change_q = 2*np.pi*F*dt #Finding phase change for this time step

            F = tn_s.F()
            phase_change_s = 2*np.pi*F*dt #Finding phase change for this time step

    #Ramsey experiment:
    cumulative_phase_q = np.cumsum(phase_change_q_matrix, axis=1) #Integral of phase change over time
    cumulative_phase_s = np.cumsum(phase_change_s_matrix, axis=1) #Integral of phase change over time

    rho_01_q_average = np.mean(0.5*np.exp(-2j*cumulative_phase_q), axis=0) #Average time evolution over the runs
    rho_01_s_average = np.mean(0.5*np.exp(-2j*cumulative_phase_s), axis=0) #Average time evolution over the runs

    #Fitting to the exponential decay function
    T2R_q = find_T2(t_values, rho_01_q_average) #Extracting T2 from the fit parameters
    
    #same for spin
    T2R_s = find_T2(t_values, rho_01_s_average) #Extracting T2 from the fit parameters

    #Hahn echo experiment:
    #Here we want to flip summing halfway through evolution for different evolution times tau.
    variable_taus = np.linspace(0, tau, N_e)
    rho_01_q_average = np.zeros(len(variable_taus), dtype=np.complex128) #Array to store the average off diagonal element of density matrix
    rho_01_s_average = np.zeros(len(variable_taus), dtype=np.complex128) #Same for spin noise
    rho_01_q_average[0] = 0.5 #inital off diagonal element
    rho_01_s_average[0] = 0.5 #inital off diagonal element
    for l, variable_tau in enumerate(variable_taus[1:]):
        #Finding index to end and beginning of summation
        halfway_index = np.argmin(np.abs(t_values - variable_tau/2))
        end_index = np.argmin(np.abs(t_values - variable_tau))

        #sum of phase change until halfway point
        cumulative_phase_q_halfway = np.sum(phase_change_q_matrix[:, :halfway_index], axis=1)
        cumulative_phase_s_halfway = np.sum(phase_change_s_matrix[:, :halfway_index], axis=1)

        #sum of phase change from halfway point to variable_tau
        cumulative_phase_q_second_half = np.sum(phase_change_q_matrix[:, halfway_index:end_index], axis=1)
        cumulative_phase_s_second_half = np.sum(phase_change_s_matrix[:, halfway_index:end_index], axis=1)

        #Adding the resulting off diagonal elements.
        rho_01_q_average[l+1] = np.mean(0.5*np.exp(-2j*cumulative_phase_q_halfway) * np.exp(2j*cumulative_phase_q_second_half)) #Flipping the sign of the second half
        rho_01_s_average[l+1] = np.mean(0.5*np.exp(-2j*cumulative_phase_s_halfway) * np.exp(2j*cumulative_phase_s_second_half)) #Flipping the sign of the second half

    #Finding T2 for Hahn echo
    T2E_q = find_T2(variable_taus, rho_01_q_average) #Extracting T2 from the fit parameters
    T2E_s = find_T2(variable_taus, rho_01_s_average) #Extracting T2 from the fit parameters

    return T2R_q, T2R_s, T2E_q, T2E_s #returning the decoherence times

def diagonalize_subspace(state_0, state_1):
    '''
    Function that takes in two degenerate states forming a subspace and returns 
    the two states as eigenstates of the projected spin operator PSzP in that subspace.

    Parameters:
        state_0 (ndarray): One of the degenerate states. Dimension (8N, )
        state_1 (ndarray): The other degenerate state. Dimension (8N, )
    '''
    #Spin operator over all sites
    Sigmaz = sp.sparse.kron(
            sp.sparse.eye(len(state_0)//8),
            sp.sparse.csr_matrix(sigmaz @ tauz)
        )

    psi = np.column_stack((state_0, state_1)) #Constructing the matrix of degenerate states
    
    G = psi.conj().T @ psi #Gram matrix

    G_vals, G_vecs = np.linalg.eigh(G) #Diagonalizing the Gram matrix

    G_inv_sqrt = G_vecs @ np.diag(1/np.sqrt(G_vals)) @ G_vecs.conj().T #inverse square root of the Gram matrix

    psi_ortho = psi@G_inv_sqrt #Orthonormalizing the degenerate states

    projected_Sz = psi_ortho.conj().T @ Sigmaz @ psi_ortho #Projecting Sz onto the degenerate subspace
    
    _, Sz_vecs = np.linalg.eigh(projected_Sz) #Diagonalizing the projected Sz

    new_state_0 = psi_ortho @ Sz_vecs[:, 0] #New state_0
    new_state_1 = psi_ortho @ Sz_vecs[:, 1] #New state_1
    return new_state_0, new_state_1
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
tau = 1e-7 #Time of free evolution max
charge_operator = tauz
spin_operator = sigmaz@tauz
lf = 10 * 10**6 #Lower frequency cutoff in Hz
hf = 1e9 #Upper frequency cutoff in Hz -> should be 1e2*lf
dt = 1/(hf*10) #Time step for simulation
A_q = 110e9 #F in paper
A_s = 3e9 #200GHz
Y = 500 #number of simulations to run
N_e = 200 #Number of taus to simulate for in Hahn echo

phi_values = np.linspace(1e-1, np.pi-1e-1, 21) #Varying phi from 0 to 2pi
t_values = np.arange(0, tau, dt) #Time values for the simulation

#%%
'''
Varying phi and calculating T2 for r = 0.00
'''

print("Performing simulation for r=0.00:")

r = 0.00 #Reflection coefficient of interfaces

T2R_charge_pure_phi = [] #Ramsey decoherence times for charge noise
T2R_spin_pure_phi = [] #Ramsey decoherence times for spin noise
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

    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_pure_phi.append(T2R_q) #Adding to list of T2 values for each phi
    T2R_spin_pure_phi.append(T2R_s) #Adding to list of T2 values for each phi
    T2E_charge_pure_phi.append(T2E_q) #Adding to list of T2 values for each phi
    T2E_spin_pure_phi.append(T2E_s) #Adding to list of T2 values for each phi

    charge_diffs_pure.append(charge_diff)
    spin_diffs_pure.append(spin_diff)

#%%
'''
Varying phi and calculating T2 for r=0.03
'''

print("Performing simulation for r=0.03:")

r = 0.03 #Reflection coefficient of interfaces

T2R_charge_impure_phi = [] #Ramsey decoherence times for charge noise
T2R_spin_impure_phi = [] #Ramsey decoherence times for spin noise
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

    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_impure_phi.append(T2R_q) #Adding to list of T2 values for each phi
    T2R_spin_impure_phi.append(T2R_s) #Adding to list of T2 values for each phi
    T2E_charge_impure_phi.append(T2E_q) #Adding to list of T2 values for each phi
    T2E_spin_impure_phi.append(T2E_s) #Adding to list of T2 values for each phi
    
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
'''
--------------------------------------------------------
REPRODUCING FIGURE 5 FROM THE PAPER BELOW HERE.
RAMSEY AND HAHN ECHO EXPERIMENT FOR R=0.0 AND R=0.03 
WITH CHARGE AND SPIN FLUCTUATORS SEPERATELY.
--------------------------------------------------------
'''

#System parameters
phi = 0.0   #Phase difference across the junction
Bz = 0.0
mu_values = np.linspace(-2.025, -2.00, 42)*t #mu values to sweep over

#%%
'''
Varying mu and calculating T2 for r=0.00.
'''

r = 0.00    #Reflection at interfaces 

#Lists to store decoherence times
T2R_charge_pure_mu = [] #Ramsey decoherence times for charge noise
T2R_spin_pure_mu = [] #Ramsey decoherence times for spin noise
T2E_charge_pure_mu = [] #Hahn echo decoherence times for charge noise
T2E_spin_pure_mu = [] #Hahn echo decoherence times for spin noise
charge_diffs_pure_mu = [] #List storing charge differences for each mu
spin_diffs_pure_mu = [] #List storing spin differences for each mu
total_spin = []
for mu in tqdm(mu_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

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

    state_0, state_1 =diagonalize_subspace(state_0, state_1) #Defining qubit states as eigenstates of projected spin operator in the subspace.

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

    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_pure_mu.append(T2R_q) #Adding to list of T2 values for each mu
    T2R_spin_pure_mu.append(T2R_s) #Adding to list of T2 values for each mu
    T2E_charge_pure_mu.append(T2E_q) #Adding to list of T2 values for each mu
    T2E_spin_pure_mu.append(T2E_s) #Adding to list of T2 values for each mu

    charge_diffs_pure_mu.append(charge_diff)
    spin_diffs_pure_mu.append(spin_diff)

#%%

'''
Varying mu and calculating T2 for r=0.03.
'''

#changing the reflectivity
r = 0.03 

#Lists to store decoherence times
T2R_charge_impure_mu = [] #Ramsey decoherence times for charge noise
T2R_spin_impure_mu = [] #Ramsey decoherence times for spin noise
T2E_charge_impure_mu = [] #Hahn echo decoherence times for charge noise
T2E_spin_impure_mu = [] #Hahn echo decoherence times for spin noise
charge_diffs_impure_mu = [] #List storing charge differences for each mu
spin_diffs_impure_mu = [] #List storing spin differences for each mu
total_spin = []
for mu in tqdm(mu_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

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

    state_0, state_1 = diagonalize_subspace(state_0, state_1) #Defining qubit states as eigenstates of projected spin operator in the subspace.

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

    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_impure_mu.append(T2R_q) #Adding to list of T2 values for each mu
    T2R_spin_impure_mu.append(T2R_s) #Adding to list of T2 values for each mu
    T2E_charge_impure_mu.append(T2E_q) #Adding to list of T2 values for each mu
    T2E_spin_impure_mu.append(T2E_s) #Adding to list of T2 values for each mu

    charge_diffs_impure_mu.append(charge_diff)
    spin_diffs_impure_mu.append(spin_diff)

# %%
'''
Plotting Figure 6 from the paper.
'''
plt.figure(figsize=(8, 4))
inverse_T2R_pure = 1/np.array(T2R_spin_pure_mu) * 1e-9 #Converting to ns^-1
inverse_T2E_pure = 1/np.array(T2E_spin_pure_mu) * 1e-9 #Converting to ns^-1
inverse_T2R_impure = 1/np.array(T2R_spin_impure_mu) * 1e-9 #Converting to ns^-1
inverse_T2E_impure = 1/np.array(T2E_spin_impure_mu) * 1e-9 #Converting to ns^-1
plt.scatter(mu_values, np.array(inverse_T2R_pure), marker='o', facecolors='none', edgecolors='tab:blue')
plt.scatter(mu_values, np.array(inverse_T2E_pure), marker='s', facecolors='none', edgecolors='tab:orange')
plt.plot(mu_values, np.array(spin_diffs_pure_mu)*(np.max(inverse_T2R_pure)/np.max(spin_diffs_pure_mu)), linestyle='--', color='tab:blue')
plt.scatter(mu_values, np.array(inverse_T2R_impure), marker='o', color='tab:blue')
plt.scatter(mu_values, np.array(inverse_T2E_impure), marker='s', color='tab:orange')
plt.plot(mu_values, np.array(spin_diffs_impure_mu)*(np.max(inverse_T2R_impure)/np.max(spin_diffs_impure_mu)), linestyle='-', color='tab:blue')
plt.xlabel(r'$\mu$')
plt.ylabel(r'$1/T_2 \; [ns^{-1}]$')
plt.xlim(-2.025*t, -2.00*t)
plt.gca().invert_xaxis()
plt.grid()
plt.show()
# %%
'''
--------------------------------------------------------
REPRODUCING FIGURE 7 FROM THE PAPER BELOW HERE.
--------------------------------------------------------
'''
phi = 0.0
mu = -2.01*t

Bz_values = np.linspace(1e-6*t, Delta/10, 21) #Varying Bz avoiding 0 bcs of degeneracy.

#%%
'''
Varying Bz and calculating T2 for r=0.00.
'''

r = 0.0

#Lists to store decoherence times
T2R_charge_pure_Bz = [] #Ramsey decoherence times for charge noise
T2R_spin_pure_Bz = [] #Ramsey decoherence times for spin noise
T2E_charge_pure_Bz = [] #Hahn echo decoherence times for charge noise
T2E_spin_pure_Bz = [] #Hahn echo decoherence times for spin noise
charge_diffs_pure_Bz = [] #List storing charge differences for each Bz
spin_diffs_pure_Bz = [] #List storing spin differences for each Bz
total_spin = []
for Bz in tqdm(Bz_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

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

    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)


    T2R_charge_pure_Bz.append(T2R_q) #Adding to list of T2 values for each Bz
    T2R_spin_pure_Bz.append(T2R_s) #Adding to list of T2 values for each Bz
    T2E_charge_pure_Bz.append(T2E_q) #Adding to list of T2 values for each Bz
    T2E_spin_pure_Bz.append(T2E_s) #Adding to list of T2 values for each Bz

    charge_diffs_pure_Bz.append(charge_diff)
    spin_diffs_pure_Bz.append(spin_diff)

#%%
'''
Varying Bz and calculating T2 for r=0.03.
'''

r = 0.03

#Lists to store decoherence times
T2R_charge_impure_Bz = [] #Ramsey decoherence times for charge noise
T2R_spin_impure_Bz = [] #Ramsey decoherence times for spin noise
T2E_charge_impure_Bz = [] #Hahn echo decoherence times for charge noise
T2E_spin_impure_Bz = [] #Hahn echo decoherence times for spin noise
charge_diffs_impure_Bz = [] #List storing charge differences for each Bz
spin_diffs_impure_Bz = [] #List storing spin differences for each Bz
total_spin = []
for Bz in tqdm(Bz_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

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

    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_impure_Bz.append(T2R_q) #Adding to list of T2 values for each Bz
    T2R_spin_impure_Bz.append(T2R_s) #Adding to list of T2 values for each Bz
    T2E_charge_impure_Bz.append(T2E_q) #Adding to list of T2 values for each Bz
    T2E_spin_impure_Bz.append(T2E_s) #Adding to list of T2 values for each Bz

    charge_diffs_impure_Bz.append(charge_diff)
    spin_diffs_impure_Bz.append(spin_diff)

#%%
'''
Plotting Figure 7 from the paper.
'''
#plotting for charge
plt.figure(figsize=(8, 4))
inverse_T2R_pure = 1/np.array(T2R_charge_pure_Bz) * 1e-9 #Converting to ns^-1
inverse_T2E_pure = 1/np.array(T2E_charge_pure_Bz) * 1e-9 #Converting to ns^-1
inverse_T2R_impure = 1/np.array(T2R_charge_impure_Bz) * 1e-9 #Converting to ns^-1
inverse_T2E_impure = 1/np.array(T2E_charge_impure_Bz) * 1e-9 #Converting to ns^-1
plt.scatter(Bz_values, np.array(inverse_T2R_pure), marker='o', facecolors='none', edgecolors='tab:blue')
plt.scatter(Bz_values, np.array(inverse_T2E_pure), marker='s', facecolors='none', edgecolors='tab:orange')
plt.plot(Bz_values, np.array(charge_diffs_pure_Bz)*(np.max(inverse_T2R_pure)/np.max(charge_diffs_pure_Bz)), linestyle='--', color='tab:blue')
plt.scatter(Bz_values, np.array(inverse_T2R_impure), marker='o', color='tab:blue')
plt.scatter(Bz_values, np.array(inverse_T2E_impure), marker='s', color='tab:orange')
plt.plot(Bz_values, np.array(charge_diffs_impure_Bz)*(np.max(inverse_T2R_impure)/np.max(charge_diffs_impure_Bz)), linestyle='-', color='tab:blue')
plt.xlabel(r'$B_z$')
plt.ylabel(r'$1/T_2 \; [ns^{-1}]$')
plt.grid()
plt.show()


#plotting for spins
plt.figure(figsize=(8, 4))
inverse_T2R_pure = 1/np.array(T2R_spin_pure_Bz) * 1e-9 #Converting to ns^-1
inverse_T2E_pure = 1/np.array(T2E_spin_pure_Bz) * 1e-9 #Converting to ns^-1
inverse_T2R_impure = 1/np.array(T2R_spin_impure_Bz) * 1e-9 #Converting to ns^-1
inverse_T2E_impure = 1/np.array(T2E_spin_impure_Bz) * 1e-9 #Converting to ns^-1
plt.scatter(Bz_values, np.array(inverse_T2R_pure), marker='o', facecolors='none', edgecolors='tab:blue')
plt.scatter(Bz_values, np.array(inverse_T2E_pure), marker='s', facecolors='none', edgecolors='tab:orange')
plt.plot(Bz_values, np.array(spin_diffs_pure_Bz)*(np.max(inverse_T2R_pure)/np.max(spin_diffs_pure_Bz)), linestyle='--', color='tab:blue')
plt.scatter(Bz_values, np.array(inverse_T2R_impure), marker='o', color='tab:blue')
plt.scatter(Bz_values, np.array(inverse_T2E_impure), marker='s', color='tab:orange')
plt.plot(Bz_values, np.array(spin_diffs_impure_Bz)*(np.max(inverse_T2R_impure)/np.max(spin_diffs_impure_Bz)), linestyle='-', color='tab:blue')
plt.xlabel(r'$B_z$')
plt.ylabel(r'$1/T_2 \; [ns^{-1}]$')
plt.grid()
plt.show()

# %%
'''
--------------------------------------------------------
HERE GOING TO REALISTIC PARAMETERS:
--------------------------------------------------------

Varying Bz and calculating T2 for realistic parameters.
'''
from experiment_match import realistic_parameters

#realistic parameters
L = realistic_parameters['L']
M = realistic_parameters['M']
N = realistic_parameters['N']
t = realistic_parameters['t']
Delta = realistic_parameters['Delta']
mu = realistic_parameters['mu']
r = realistic_parameters['r']

alpha = realistic_parameters['alpha']
alpha_prime = realistic_parameters['alpha_prime']
mu_prime = realistic_parameters['mu_prime']

Bz_70mT = 2.1e-4*t

Bz_values = np.linspace(1e-7, Bz_70mT, 21) #Varying Bz 

phi = 0.0

T2R_charge_p0_real_Bz = [] #Ramsey decoherence times for charge noise
T2R_spin_p0_real_Bz = [] #Ramsey decoherence times for spin
T2E_charge_p0_real_Bz = [] #Hahn echo decoherence times for charge noise
T2E_spin_p0_real_Bz = [] #Hahn echo decoherence times for spin noise
charge_diffs_p0_real_Bz = [] #List storing charge differences for each Bz
spin_diffs_p0_real_Bz = [] #List storing spin differences for each Bz

for Bz in tqdm(Bz_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states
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


    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_p0_real_Bz.append(T2R_q) #Adding to list of T2 values for each Bz
    T2R_spin_p0_real_Bz.append(T2R_s) #Adding to list of T2 values for each Bz
    T2E_charge_p0_real_Bz.append(T2E_q) #Adding to list of T2 values for each Bz
    T2E_spin_p0_real_Bz.append(T2E_s) #Adding to list of T2 values for each Bz

    charge_diffs_p0_real_Bz.append(charge_diff)
    spin_diffs_p0_real_Bz.append(spin_diff)

#doing exactly the same for phi = -pi/2
phi = -np.pi/2

T2R_charge_p1_real_Bz = [] #Ramsey decoherence times for charge noise
T2R_spin_p1_real_Bz = [] #Ramsey decoherence times for spin
T2E_charge_p1_real_Bz = [] #Hahn echo decoherence times for charge noise
T2E_spin_p1_real_Bz = [] #Hahn echo decoherence times for spin noise
charge_diffs_p1_real_Bz = [] #List storing charge differences for each Bz
spin_diffs_p1_real_Bz = [] #List storing spin differences for each Bz


for Bz in tqdm(Bz_values):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states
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
    
    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_p1_real_Bz.append(T2R_q) #Adding to list of T2 values for each Bz
    T2R_spin_p1_real_Bz.append(T2R_s) #Adding to list of T2 values for each Bz
    T2E_charge_p1_real_Bz.append(T2E_q) #Adding to list of T2 values for each Bz
    T2E_spin_p1_real_Bz.append(T2E_s) #Adding to list of T2 values for each Bz

    charge_diffs_p1_real_Bz.append(charge_diff)
    spin_diffs_p1_real_Bz.append(spin_diff)

#%%
'''
Plotting Figure 9 from the paper.
'''

#Magnetic fluctuators above and charge fluctuators below
fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
#plotting for charge
axs[0].scatter(Bz_values, 1/np.array(T2R_charge_p0_real_Bz) * 1e-9, marker='o', facecolors='none', edgecolors='tab:blue', label=r'$\phi = 0$')
axs[0].scatter(Bz_values, 1/np.array(T2R_charge_p1_real_Bz) * 1e-9, marker='o', color='tab:blue', label=r'$\phi = -\pi/2$')
axs[0].scatter(Bz_values, 1/np.array(T2E_charge_p0_real_Bz) * 1e-9, marker='s', facecolors='none', edgecolors='tab:orange', label=r'$\phi = 0$')
axs[0].scatter(Bz_values, 1/np.array(T2E_charge_p1_real_Bz) * 1e-9, marker='s', color='tab:orange', label=r'$\phi = -\pi/2$')
axs[0].plot(Bz_values, np.array(charge_diffs_p0_real_Bz)*(np.max(1/np.array(T2R_charge_p0_real_Bz   )* 1e-9)/np.max(charge_diffs_p0_real_Bz)), linestyle='--', color='tab:blue')
axs[0].plot(Bz_values, np.array(charge_diffs_p1_real_Bz)*(np.max(1/np.array(T2R_charge_p1_real_Bz   )* 1e-9)/np.max(charge_diffs_p1_real_Bz)), linestyle='-', color='tab:blue')
axs[0].set_ylabel(r'$1/T_2 \; [ns^{-1}]$')
axs[0].set_title('Charge Fluctuators')
axs[0].grid()
axs[0].set_ylim(0, 0.2)

#plotting for spin
axs[1].scatter(Bz_values, 1/np.array(T2R_spin_p0_real_Bz) * 1e-9, marker='o', facecolors='none', edgecolors='tab:blue', label=r'$\phi = 0$')
axs[1].scatter(Bz_values, 1/np.array(T2R_spin_p1_real_Bz) * 1e-9, marker='o', color='tab:blue', label=r'$\phi = -\pi/2$')
axs[1].scatter(Bz_values, 1/np.array(T2E_spin_p0_real_Bz) * 1e-9, marker='s', facecolors='none', edgecolors='tab:orange', label=r'$\phi = 0$')
axs[1].scatter(Bz_values, 1/np.array(T2E_spin_p1_real_Bz) * 1e-9, marker='s', color='tab:orange', label=r'$\phi = -\pi/2$')
axs[1].plot(Bz_values, np.array(spin_diffs_p0_real_Bz)*(np.max(1/np.array(T2R_spin_p0_real_Bz   )* 1e-9)/np.max(spin_diffs_p0_real_Bz)), linestyle='--', color='tab:blue')
axs[1].plot(Bz_values, np.array(spin_diffs_p1_real_Bz)*(np.max(1/np.array(T2R_spin_p1_real_Bz   )* 1e-9)/np.max(spin_diffs_p1_real_Bz)), linestyle='-', color='tab:blue')
axs[1].set_ylabel(r'$1/T_2 \; [ns^{-1}]$')
axs[1].set_title('Spin Fluctuators')
axs[1].grid()
axs[1].set_ylim(0, 0.2)

plt.xlabel(r'$B_z$')
plt.tight_layout()
plt.show()
# %%
'''
Varying phi and finding T2 with realistic parameters.
Reproducing Figure 10 from the paper.
'''

phi_vals = np.linspace(-np.pi, np.pi, 41)

#first with bz = 0
Bz = 0

T2R_charge_B0_real_Bz = [] #Ramsey decoherence times for charge noise
T2R_spin_B0_real_Bz = [] #Ramsey decoherence times for spin
T2E_charge_B0_real_Bz = [] #Hahn echo decoherence times for charge noise
T2E_spin_B0_real_Bz = [] #Hahn echo decoherence times for spin noise
charge_diffs_B0_real_Bz = [] #List storing charge differences for each Bz
spin_diffs_B0_real_Bz = [] #List storing spin differences for each Bz

for phi in tqdm(phi_vals):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian
    
    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states
    state_0 = eigenstates[:, 0]
    energy_0 = eigenvalues[0]
    state_1 = eigenstates[:, 1]
    energy_1 = eigenvalues[1]

    #for Bz = 0 and phi = 0 we get degenerate states, need to diagonalize in projected spin operator.
    if phi == 0.0: 
        state_0, state_1 = diagonalize_subspace(state_0, state_1)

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


    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_B0_real_Bz.append(T2R_q) #Adding to list of T2 values for each Bz
    T2R_spin_B0_real_Bz.append(T2R_s) #Adding to list of T2 values for each Bz
    T2E_charge_B0_real_Bz.append(T2E_q) #Adding to list of T2 values for each Bz
    T2E_spin_B0_real_Bz.append(T2E_s) #Adding to list of T2 values for each Bz

    charge_diffs_B0_real_Bz.append(charge_diff)
    spin_diffs_B0_real_Bz.append(spin_diff)

Bz = Bz_70mT

T2R_charge_B70_real_Bz = [] #Ramsey decoherence times for charge noise
T2R_spin_B70_real_Bz = [] #Ramsey decoherence times for spin
T2E_charge_B70_real_Bz = [] #Hahn echo decoherence times for charge noise
T2E_spin_B70_real_Bz = [] #Hahn echo decoherence times for spin noise
charge_diffs_B70_real_Bz = [] #List storing charge differences for each Bz
spin_diffs_B70_real_Bz = [] #List storing spin differences for each Bz

for phi in tqdm(phi_vals):
    H_tb = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian
    
    #diagonalizing the Hamiltonian
    eigenvalues, eigenstates = H_tb.diagonalize(k=12, tol=1e-15, maxiter=100000)

    #ordering eigenvalues and eigenstates after energy
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]     

    #keeping only positive eigenvalue states
    keep_idx = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep_idx]
    eigenstates = eigenstates[:, keep_idx]

    #picking out our qubit system states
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


    #Perform the decoherence simulation
    T2R_q, T2R_s, T2E_q, T2E_s = simulate_telegraph_decoherence(state_0, state_1, A_q, A_s, charge_operator, spin_operator, L, M, Nt, lf, hf, Y, tau, t_values, N_e)

    T2R_charge_B70_real_Bz.append(T2R_q) #Adding to list of T2 values for each Bz
    T2R_spin_B70_real_Bz.append(T2R_s) #Adding to list of T2 values for each Bz
    T2E_charge_B70_real_Bz.append(T2E_q) #Adding to list of T2 values for each Bz
    T2E_spin_B70_real_Bz.append(T2E_s) #Adding to list of T2 values for each Bz

    charge_diffs_B70_real_Bz.append(charge_diff)
    spin_diffs_B70_real_Bz.append(spin_diff)

#%%
'''
Plotting Figure 10 from the paper.
'''

fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
#plotting for charge
axs[0].scatter(phi_vals, 1/np.array(T2R_charge_B0_real_Bz) * 1e-9, marker='o', facecolors='none', edgecolors='tab:blue', label=r'$B_z = 0$')
axs[0].scatter(phi_vals, 1/np.array(T2R_charge_B70_real_Bz) * 1e-9, marker='o', color='tab:blue', label=r'$B_z = 70 mT$')
axs[0].scatter(phi_vals, 1/np.array(T2E_charge_B0_real_Bz) * 1e-9, marker='s', facecolors='none', edgecolors='tab:orange', label=r'$B_z = 0$')
axs[0].scatter(phi_vals, 1/np.array(T2E_charge_B70_real_Bz) * 1e-9, marker='s', color='tab:orange', label=r'$B_z = 70 mT$')
axs[0].plot(phi_vals, np.array(charge_diffs_B0_real_Bz)*(np.max(1/np.array(T2R_charge_B0_real_Bz   )* 1e-9)/np.max(charge_diffs_B0_real_Bz)), linestyle='--', color='tab:blue')
axs[0].plot(phi_vals, np.array(charge_diffs_B70_real_Bz)*(np.max(1/np.array(T2R_charge_B70_real_Bz   )* 1e-9)/np.max(charge_diffs_B70_real_Bz)), linestyle='-', color='tab:blue')
axs[0].set_ylabel(r'$1/T_2 \; [ns^{-1}]$')
axs[0].set_title('Charge Fluctuators')
axs[0].grid()

#plotting for spin
axs[1].scatter(phi_vals, 1/np.array(T2R_spin_B0_real_Bz) * 1e-9, marker='o', facecolors='none', edgecolors='tab:blue', label=r'$B_z = 0$')
axs[1].scatter(phi_vals, 1/np.array(T2R_spin_B70_real_Bz)   * 1e-9, marker='o', color='tab:blue', label=r'$B_z = 70 mT$')
axs[1].scatter(phi_vals, 1/np.array(T2E_spin_B0_real_Bz) * 1e-9, marker='s', facecolors='none', edgecolors='tab:orange', label=r'$B_z = 0$')
axs[1].scatter(phi_vals, 1/np.array(T2E_spin_B70_real_Bz) * 1e-9, marker='s', color='tab:orange', label=r'$B_z = 70 mT$')
axs[1].plot(phi_vals, np.array(spin_diffs_B0_real_Bz)*(np.max(1/np.array(T2R_spin_B0_real_Bz   )* 1e-9)/np.max(spin_diffs_B0_real_Bz)), linestyle='--', color='tab:blue')
axs[1].plot(phi_vals, np.array(spin_diffs_B70_real_Bz)*(np.max(1/np.array(T2R_spin_B70_real_Bz   )* 1e-9)/np.max(spin_diffs_B70_real_Bz)), linestyle='-', color='tab:blue')
axs[1].set_ylabel(r'$1/T_2 \; [ns^{-1}]$')
axs[1].set_title('Spin Fluctuators')
axs[1].grid()

plt.xlabel(r'$\phi$')
plt.tight_layout()
plt.show()
# %%
