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

#Exponential to fit, with eps fixed to the known start value 0.5 and t in ns
def exp_decay(t, T2, k, lam): #following form in paper
    return 0.5*np.exp(-(t/T2)**k) + lam
 
def find_T2(tau_values, rho_01_average, floor=0.1, min_points=6):
    t = tau_values*1e9 #fitting in ns so all parameters are of order 1
    y = np.abs(rho_01_average)
 
    #Model-free T2: first time the signal drops below 0.5/e (linear interpolation)
    i_e = np.argmax(y < 0.5/np.e)
    if i_e > 0:
        T2_guess = t[i_e-1] + (0.5/np.e - y[i_e-1])*(t[i_e] - t[i_e-1])/(y[i_e] - y[i_e-1])
    else:
        T2_guess = t[-1]*np.sqrt(-1/np.log(2*y[-1])) if y[-1] < 0.5 else 100*t[-1] #never reached 1/e, Gaussian extrapolation
 
    #Only fit the decaying part, stop when the signal reaches the noise floor
    i_floor = np.argmax(y < floor)
    n = i_floor if i_floor > 0 else len(t)
    n = min(max(n, min_points), len(t))
 
    try:
        popt, _ = curve_fit(exp_decay, t[:n], y[:n], p0=[T2_guess, 2.0, 0.0],
                            bounds=([0.1*(t[1]-t[0]), 0.5, 0.0], [1e3*t[-1], 4.0, 0.1]), maxfev=10000)
        T2 = popt[0]
    except (RuntimeError, ValueError):
        T2 = T2_guess #fit failed, falling back on the 1/e time
 
    if i_e > 0 and i_e < 5:
        print(f'Warning: decay at T2 ~ {T2_guess:.2g} ns resolved by only {i_e} time steps, use a finer time grid')
 
    return T2*1e-9 #back to seconds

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
        np.random.seed(run) #setting the seed for reproducibility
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

    plt.plot(t_values, np.abs(rho_01_q_average), label='Charge noise')
    plt.plot(t_values, np.abs(rho_01_s_average), label='Spin noise')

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
RAMSEY AND HAHN ECHO EXPERIMENT FOR R=0.0 AND R=0.06 
WITH CHARGE AND SPIN FLUCTUATORS SEPERATELY.
--------------------------------------------------------
'''
#Parameters of the system
t = 1.0 * ev            #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -1.99*t            #Chemical potential. Here different from printed paper to work
mu_prime = 1e-2*t       #Second band chemical potential
M = 1000                #Number of sites for left and right
L = 200                 #Number of sites for the link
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
A_q = 100e9 #F in paper
A_s = 3e9 #200GHz
Y = 500 #number of simulations to run
N_e = 200 #Number of taus to simulate for in Hahn echo

phi_values = np.linspace(1e-1, np.pi-1e-1, 19) #Varying phi from 0 to 2pi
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
Varying phi and calculating T2 for r=0.06
'''

print("Performing simulation for r=0.06:")

r = 0.06 #Reflection coefficient of interfaces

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
# Plotting inverse charge decoherence times
inverse_T2R_charge_pure = 1 / np.array(T2R_charge_pure_phi) * 1e-9
inverse_T2R_charge_impure = 1 / np.array(T2R_charge_impure_phi) * 1e-9
inverse_T2E_charge_pure = 1 / np.array(T2E_charge_pure_phi) * 1e-9
inverse_T2E_charge_impure = 1 / np.array(T2E_charge_impure_phi) * 1e-9

fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)

# Charge differences, rescaled to the Ramsey data
ax.plot(phi_values, np.array(charge_diffs_pure) * (np.max(inverse_T2R_charge_pure) / np.max(charge_diffs_pure)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(phi_values, np.array(charge_diffs_impure) * (np.max(inverse_T2R_charge_impure) / np.max(charge_diffs_impure)), linestyle='-', color='tab:blue', zorder=1)

# Hahn echo
ax.scatter(phi_values, inverse_T2E_charge_pure, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(phi_values, inverse_T2E_charge_impure, marker='s', s=14, color='tab:orange', zorder=2)

# Ramsey
ax.scatter(phi_values, inverse_T2R_charge_pure, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(phi_values, inverse_T2R_charge_impure, marker='o', s=14, color='tab:blue', zorder=3)

ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xticks([0, np.pi / 2, np.pi], labels=[r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlim(0, np.pi)

fig.savefig('./plots/decoherence_charge_phi_variation.pdf', format='pdf')
plt.show()


# Plotting inverse spin decoherence times
inverse_T2R_spin_pure = 1 / np.array(T2R_spin_pure_phi) * 1e-9
inverse_T2R_spin_impure = 1 / np.array(T2R_spin_impure_phi) * 1e-9
inverse_T2E_spin_pure = 1 / np.array(T2E_spin_pure_phi) * 1e-9
inverse_T2E_spin_impure = 1 / np.array(T2E_spin_impure_phi) * 1e-9

fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)

# Spin differences, rescaled to the Ramsey data
ax.plot(phi_values, np.array(spin_diffs_pure) * (np.max(inverse_T2R_spin_pure) / np.max(spin_diffs_pure)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(phi_values, np.array(spin_diffs_impure) * (np.max(inverse_T2R_spin_impure) / np.max(spin_diffs_impure)), linestyle='-', color='tab:blue', zorder=1)

# Hahn echo
ax.scatter(phi_values, inverse_T2E_spin_pure, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(phi_values, inverse_T2E_spin_impure, marker='s', s=14, color='tab:orange', zorder=2)

# Ramsey
ax.scatter(phi_values, inverse_T2R_spin_pure, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(phi_values, inverse_T2R_spin_impure, marker='o', s=14, color='tab:blue', zorder=3)

ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xticks([0, np.pi / 2, np.pi], labels=[r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlim(0, np.pi)

fig.savefig('./plots/decoherence_spin_phi_variation.pdf', format='pdf')
plt.show()
# %%
'''
--------------------------------------------------------
REPRODUCING FIGURE 6 FROM THE PAPER BELOW HERE.
RAMSEY AND HAHN ECHO EXPERIMENT FOR R=0.0 AND R=0.06 
WITH CHARGE AND SPIN FLUCTUATORS SEPERATELY.
--------------------------------------------------------
'''

#System parameters
phi = 0.0   #Phase difference across the junction
Bz = 0.0
mu_values = np.linspace(-2.005, -1.98, 42)*t #mu values to sweep over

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
Varying mu and calculating T2 for r=0.06.
'''

#changing the reflectivity
r = 0.06 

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
inverse_T2R_pure = 1 / np.array(T2R_spin_pure_mu) * 1e-9
inverse_T2E_pure = 1 / np.array(T2E_spin_pure_mu) * 1e-9
inverse_T2R_impure = 1 / np.array(T2R_spin_impure_mu) * 1e-9
inverse_T2E_impure = 1 / np.array(T2E_spin_impure_mu) * 1e-9
delta_mu_values = mu_values / t + 2.00

fig, ax = plt.subplots(figsize=(5.8, 1.93))
fig.subplots_adjust(left=0.4 / 2.9, right=1 - 0.2 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)

# Spin differences, rescaled to the Ramsey data
ax.plot(delta_mu_values, np.array(spin_diffs_pure_mu) * (np.max(inverse_T2R_pure) / np.max(spin_diffs_pure_mu)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(delta_mu_values, np.array(spin_diffs_impure_mu) * (np.max(inverse_T2R_impure) / np.max(spin_diffs_impure_mu)), linestyle='-', color='tab:blue', zorder=1)

# Hahn echo
ax.scatter(delta_mu_values, inverse_T2E_pure, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(delta_mu_values, inverse_T2E_impure, marker='s', s=14, color='tab:orange', zorder=2)

# Ramsey
ax.scatter(delta_mu_values, inverse_T2R_pure, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(delta_mu_values, inverse_T2R_impure, marker='o', s=14, color='tab:blue', zorder=3)

ax.set_xlabel(r'$\delta\mu$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xlim(-0.005, 0.02)
ax.set_xticks([-0.005, 0, 0.02], labels=[r'$-\mu_1$', r'$0$', r'$\mu_2$'])
ax.invert_xaxis()

fig.savefig('./plots/decoherence_spin_mu_variation.pdf', format='pdf')
plt.show()
# %%
'''
--------------------------------------------------------
REPRODUCING FIGURE 7 FROM THE PAPER BELOW HERE.
--------------------------------------------------------
'''
phi = 0.0
mu = -1.99*t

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
Varying Bz and calculating T2 for r=0.06.
'''

r = 0.06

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
# Plotting for charge
inverse_T2R_pure = 1 / np.array(T2R_charge_pure_Bz) * 1e-9
inverse_T2E_pure = 1 / np.array(T2E_charge_pure_Bz) * 1e-9
inverse_T2R_impure = 1 / np.array(T2R_charge_impure_Bz) * 1e-9
inverse_T2E_impure = 1 / np.array(T2E_charge_impure_Bz) * 1e-9

fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)

ax.plot(Bz_values, np.array(charge_diffs_pure_Bz) * (np.max(inverse_T2R_pure) / np.max(charge_diffs_pure_Bz)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(Bz_values, np.array(charge_diffs_impure_Bz) * (np.max(inverse_T2R_impure) / np.max(charge_diffs_impure_Bz)), linestyle='-', color='tab:blue', zorder=1)
ax.scatter(Bz_values, inverse_T2E_pure, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(Bz_values, inverse_T2E_impure, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(Bz_values, inverse_T2R_pure, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(Bz_values, inverse_T2R_impure, marker='o', s=14, color='tab:blue', zorder=3)

ax.set_xlabel(r'$B_z$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xlim(Bz_values[0], Bz_values[-1])
ax.set_xticks([Bz_values[0], Bz_values[-1]], labels=[r'$0$', r'$\Delta/10$'])

fig.savefig('./plots/decoherence_charge_Bz_variation.pdf', format='pdf')
plt.show()


# Plotting for spin
inverse_T2R_pure = 1 / np.array(T2R_spin_pure_Bz) * 1e-9
inverse_T2E_pure = 1 / np.array(T2E_spin_pure_Bz) * 1e-9
inverse_T2R_impure = 1 / np.array(T2R_spin_impure_Bz) * 1e-9
inverse_T2E_impure = 1 / np.array(T2E_spin_impure_Bz) * 1e-9

fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)

ax.plot(Bz_values, np.array(spin_diffs_pure_Bz) * (np.max(inverse_T2R_pure) / np.max(spin_diffs_pure_Bz)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(Bz_values, np.array(spin_diffs_impure_Bz) * (np.max(inverse_T2R_impure) / np.max(spin_diffs_impure_Bz)), linestyle='-', color='tab:blue', zorder=1)
ax.scatter(Bz_values, inverse_T2E_pure, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(Bz_values, inverse_T2E_impure, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(Bz_values, inverse_T2R_pure, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(Bz_values, inverse_T2R_impure, marker='o', s=14, color='tab:blue', zorder=3)

ax.set_xlabel(r'$B_z$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xlim(Bz_values[0], Bz_values[-1])
ax.set_xticks([Bz_values[0], Bz_values[-1]], labels=[r'$0$', r'$\Delta/10$'])
ax.set_ylim(0,0.35)

fig.savefig('./plots/decoherence_spin_Bz_variation.pdf', format='pdf')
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

Bz_70mT = realistic_parameters['Bz70mT']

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

# Plotting for charge
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)
ax.plot(Bz_values, np.array(charge_diffs_p0_real_Bz) * (np.max(1 / np.array(T2R_charge_p0_real_Bz) * 1e-9) / np.max(charge_diffs_p0_real_Bz)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(Bz_values, np.array(charge_diffs_p1_real_Bz) * (np.max(1 / np.array(T2R_charge_p1_real_Bz) * 1e-9) / np.max(charge_diffs_p1_real_Bz)), linestyle='-', color='tab:blue', zorder=1)
ax.scatter(Bz_values, 1 / np.array(T2E_charge_p0_real_Bz) * 1e-9, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(Bz_values, 1 / np.array(T2E_charge_p1_real_Bz) * 1e-9, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(Bz_values, 1 / np.array(T2R_charge_p0_real_Bz) * 1e-9, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(Bz_values, 1 / np.array(T2R_charge_p1_real_Bz) * 1e-9, marker='o', s=14, color='tab:blue', zorder=3)
ax.set_xlabel(r'$B_z \;[\mathrm{mT}]$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xlim(Bz_values[0], Bz_values[-1])
ax.set_xticks([Bz_values[0], Bz_values[-1]], labels=[r'$0$', r'$70$'])
fig.savefig('./plots/decoherence_charge_realistic_Bz_variation.pdf', format='pdf')
plt.show()


# Plotting for spin
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)
ax.plot(Bz_values, np.array(spin_diffs_p0_real_Bz) * (np.max(1 / np.array(T2R_spin_p0_real_Bz) * 1e-9) / np.max(spin_diffs_p0_real_Bz)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(Bz_values, np.array(spin_diffs_p1_real_Bz) * (np.max(1 / np.array(T2R_spin_p1_real_Bz) * 1e-9) / np.max(spin_diffs_p1_real_Bz)), linestyle='-', color='tab:blue', zorder=1)
ax.scatter(Bz_values, 1 / np.array(T2E_spin_p0_real_Bz) * 1e-9, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(Bz_values, 1 / np.array(T2E_spin_p1_real_Bz) * 1e-9, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(Bz_values, 1 / np.array(T2R_spin_p0_real_Bz) * 1e-9, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(Bz_values, 1 / np.array(T2R_spin_p1_real_Bz) * 1e-9, marker='o', s=14, color='tab:blue', zorder=3)
ax.set_xlabel(r'$B_z \;[\mathrm{mT}]$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xlim(Bz_values[0], Bz_values[-1])
ax.set_xticks([Bz_values[0], Bz_values[-1]], labels=[r'$0$', r'$70$'])
ax.set_ylim(0, 0.4)
fig.savefig('./plots/decoherence_spin_realistic_Bz_variation.pdf', format='pdf')
plt.show()
# %%
'''
Varying phi and finding T2 with realistic parameters.
Reproducing Figure 10 from the paper.
'''

phi_vals = np.linspace(-np.pi, np.pi, 21)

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
    if phi == 0.0 or phi == -np.pi or phi == np.pi: 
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

# Plotting for charge
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)
ax.plot(phi_vals, np.array(charge_diffs_B0_real_Bz) * (np.max(1 / np.array(T2R_charge_B0_real_Bz) * 1e-9) / np.max(charge_diffs_B0_real_Bz)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(phi_vals, np.array(charge_diffs_B70_real_Bz) * (np.max(1 / np.array(T2R_charge_B70_real_Bz) * 1e-9) / np.max(charge_diffs_B70_real_Bz)), linestyle='-', color='tab:blue', zorder=1)
ax.scatter(phi_vals, 1 / np.array(T2E_charge_B0_real_Bz) * 1e-9, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(phi_vals, 1 / np.array(T2E_charge_B70_real_Bz) * 1e-9, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(phi_vals, 1 / np.array(T2R_charge_B0_real_Bz) * 1e-9, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(phi_vals, 1 / np.array(T2R_charge_B70_real_Bz) * 1e-9, marker='o', s=14, color='tab:blue', zorder=3)
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xticks([-np.pi, 0, np.pi], labels=[r'$-\pi$', r'$0$', r'$\pi$'])
ax.set_xlim(-np.pi, np.pi)
fig.savefig('./plots/decoherence_charge_phi_realistic_Bz_variation.pdf', format='pdf')
plt.show()


# Plotting for spin
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.5 / 2.9, right=1 - 0.15 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)
ax.plot(phi_vals, np.array(spin_diffs_B0_real_Bz) * (np.max(1 / np.array(T2R_spin_B0_real_Bz) * 1e-9) / np.max(spin_diffs_B0_real_Bz)), linestyle='--', color='tab:blue', zorder=1)
ax.plot(phi_vals, np.array(spin_diffs_B70_real_Bz) * (np.max(1 / np.array(T2R_spin_B70_real_Bz) * 1e-9) / np.max(spin_diffs_B70_real_Bz)), linestyle='-', color='tab:blue', zorder=1)
ax.scatter(phi_vals, 1 / np.array(T2E_spin_B0_real_Bz) * 1e-9, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(phi_vals, 1 / np.array(T2E_spin_B70_real_Bz) * 1e-9, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(phi_vals, 1 / np.array(T2R_spin_B0_real_Bz) * 1e-9, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(phi_vals, 1 / np.array(T2R_spin_B70_real_Bz) * 1e-9, marker='o', s=14, color='tab:blue', zorder=3)
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xticks([-np.pi, 0, np.pi], labels=[r'$-\pi$', r'$0$', r'$\pi$'])
ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(0, 0.4)
fig.savefig('./plots/decoherence_spin_phi_realistic_Bz_variation.pdf', format='pdf')
plt.show()
# %%
#Legend for decoherence plots
from matplotlib.lines import Line2D
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='tab:blue', marker='o', linestyle='none'),
           Line2D([0], [0], color='tab:orange', marker='s', linestyle='none'),
           Line2D([0], [0], color='tab:blue', linestyle='-'),
           Line2D([0], [0], color='k', marker='o', linestyle='-'),
           Line2D([0], [0], color='k', marker='o', markerfacecolor='none', linestyle='--')]
labels = ['Ramsey', 'Echo', r'Scaled $\delta S_z$ (a), $\delta Q$ (b)', r'$r=0.06$', r'$r=0$']
fig.legend(handles, labels, loc='center', ncol=5, frameon=False, handlelength=2.5, columnspacing=1.0)
plt.savefig('./plots/decoherence_legend.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
# %%
#Legend for decoherence plots
from matplotlib.lines import Line2D
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='tab:blue', marker='o', linestyle='none'),
           Line2D([0], [0], color='tab:orange', marker='s', linestyle='none'),
           Line2D([0], [0], color='tab:blue', linestyle='-'),
           Line2D([0], [0], color='k', marker='o', linestyle='-'),
           Line2D([0], [0], color='k', marker='o', markerfacecolor='none', linestyle='--')]
labels = ['Ramsey', 'Hahn echo', r'scaled $\delta S_z$', r'$r=0.06$', r'$r=0$']
fig.legend(handles, labels, loc='center', ncol=5, frameon=False, handlelength=2.5, columnspacing=1.0)
plt.savefig('./plots/decoherence_legend_dmu.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
# %%
#Legend for decoherence plots
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='tab:blue', marker='o', linestyle='none'),
           Line2D([0], [0], color='tab:orange', marker='s', linestyle='none'),
           Line2D([0], [0], color='tab:blue', linestyle='-'),
           Line2D([0], [0], color='k', marker='o', linestyle='-'),
           Line2D([0], [0], color='k', marker='o', markerfacecolor='none', linestyle='--')]
labels = ['Ramsey', 'Echo', r'scaled $\delta S_z$ (a), $\delta Q$ (b)', r'$B_z=70\,\mathrm{mT}$', r'$B_z=0$']
fig.legend(handles, labels, loc='center', ncol=5, frameon=False, handlelength=2.5, columnspacing=1.2)
plt.savefig('./plots/decoherence_realistic_legend.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
# %%
#Legend for decoherence plots for spin bath 
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='tab:blue', marker='o', linestyle='none'),
           Line2D([0], [0], color='tab:orange', marker='s', linestyle='none'),
           Line2D([0], [0], color='k', marker='o', linestyle='none'),
           Line2D([0], [0], color='k', marker='o', markerfacecolor='none', linestyle='none')]
labels = ['Ramsey', 'Echo', 'long-range coupling', 'local coupling']
fig.legend(handles, labels, loc='center', ncol=4, frameon=False, handlelength=1.5, columnspacing=2)
plt.savefig('./plots/spinbath_legend.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
# %%
