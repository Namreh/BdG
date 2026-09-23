'''
---------------------------------------------------------------------------------------------------------------------------------------
Reproduction of spin bath decoherence calculation results found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('../style.mplstyle')
from tqdm import tqdm
from asq import LongRangeSpinBathSystem, Hamiltonian, SpinBathSystem, SpinBathOperators, sigmaz, tauz
from scipy.optimize import curve_fit
rng = np.random.default_rng(42) #for reproducibility

#Defining helper functions

#Exponential to fit
def exp_decay(t, T2, k, eps, lam): #following form in paper
    return eps*np.exp(-(t/T2)**k) + lam

def find_T2(tau_values, rho_01_average):
    popt, _ = curve_fit(exp_decay, tau_values, np.abs(rho_01_average), p0=[1e-9, 1.0, 0.5, 0.0], maxfev=30000)
    T2 = popt[0] #Extracting T2 from the fit parameters

    return T2

def simulate_spinbath_decoherence(N_I, q0, q1, E0, E1, M, L, mean_An, var_An, mean_bn, var_bn, mean_omegan, var_omegan, operators, rng=rng, long_range=False):
    end_time = 1e-7
    steps = 200
    dt = end_time / steps

    #time values corresponding to ending at 1e-6 seconds with 500 steps
    t_vals = np.linspace(0, end_time, steps+1)
    #Ramsey experiment first
    rho_01_ramsey = np.zeros(steps+1, dtype=np.complex128)
    rho_01_ramsey[0] = 0.5 * 20 #initial value of the off-diagonal element
    for _ in range(20):
        #create spin bath system
        if not long_range:
            system = SpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, rng=rng)

        else:
            system = LongRangeSpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, rng=rng)

        #evaluate system, speeds up by not considering all time steps.
        for i in range(steps):
            system.evolve_state(dt) #evolve for a time

            rho_01_ramsey[i+1] += system.get_off_diagonal() #finding off-diagonal element of the density matrix

    rho_01_ramsey = rho_01_ramsey / 20 #average over 20 runs

    #find T2 from the Ramsey experiment
    T2R = find_T2(t_vals, rho_01_ramsey)
    
    #Hahn echo experiment
    tau_values = np.linspace(0, end_time, steps)
    rho_01_hahn = np.zeros(len(tau_values), dtype=np.complex128)
    rho_01_hahn[0] = 0.5 * 20 #initial value of the off-diagonal element
    for _ in range(20):
        #create spin bath system
        if not long_range:
            system = SpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, rng=rng)
        else:
            system = LongRangeSpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, rng=rng)
            
        initial_state = system.state.copy() #save initial state

        for i, tau in enumerate(tau_values[1:]):
            system.evolve_state(tau/2) #evolve first tau/2

            system.pi_rotation() #apply pi pulse

            system.evolve_state(tau/2) #evolve last tau/2

            #finding off-diagonal element of the density matrix
            rho_01_hahn[i+1] += system.get_off_diagonal()
            
            system.state = initial_state.copy() #reset state for next tau
            
    rho_01_hahn = rho_01_hahn / 20 #average over 20 runs

    #find T2 from the Hahn echo experiment
    T2E = find_T2(tau_values, rho_01_hahn)

    return T2R, T2E

#%%
'''
Testing spin bath implementation
'''

#DEFINING THE REALISTIC PARAMETERS
from experiment_match import realistic_parameters

t = realistic_parameters['t']
Delta = realistic_parameters['Delta']      
mu = realistic_parameters['mu']
r = realistic_parameters['r']
L = realistic_parameters['L']
M = realistic_parameters['M']
N = realistic_parameters['N']
Bz70mT = realistic_parameters['Bz70mT'] #This is 70mT in the paper.

phi = 0
Bz = Bz70mT

alpha = realistic_parameters['alpha']               #Spin-orbit approx!
alpha_prime = realistic_parameters['alpha_prime']   #Interband spin-orbit approx!
mu_prime = realistic_parameters['mu_prime']         #Interband chemical potential

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

eigenvalues, eigenstates = H.diagonalize(k=12, tol=1e-15, maxiter=100000)


#Sort eigenvalues and states
sort = np.argsort(eigenvalues)
eigenvalues = eigenvalues[sort]
eigenstates = eigenstates[:, sort]

#Keep only positive
keep = np.where(eigenvalues > 0)[0]
eigenvalues = eigenvalues[keep]
eigenstates = eigenstates[:, keep]

q0 = eigenstates[:, 0]
q1 = eigenstates[:, 1]
E0 = eigenvalues[0]*50e12 #Hz
E1 = eigenvalues[1]*50e12 #Hz

print(f"Qubit energy splitting: {(E1-E0)/2:.3e} Hz")

mean_An = 4e9 #4 GHz
var_An = 4e9 #4 GHz
mean_bn = 4e9 #4 GHz
var_bn = 2e9 #4 GHz
mean_omegan = 1e9 #1 GHz
var_omegan = 5e8 #1 GHz

#create operators for the spin bath, saves computation
operators = SpinBathOperators(N_I=7)

T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan,operators=operators)
print(f"T2 from Ramsey experiment: {T2R:.3e} s")
print(f"T2 from Hahn echo experiment: {T2E:.3e} s")
# %%
'''
---------------------------------------------------
UNDER HERE WE REPRODUCE FIGURE 11 FROM THE PAPER.
---------------------------------------------------


Varying first Bz to see how T2 changes
'''

phi = -np.pi/2
Bz_values = np.linspace(0, Bz70mT, 20)

T2R_values_Bz_short = []
T2E_values_Bz_short = []
T2R_values_Bz_long = []
T2E_values_Bz_long = []
for Bz in tqdm(Bz_values):
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=6, tol=1e-15, maxiter=100000)

    #Sort eigenvalues and states
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    #Keep only positive
    keep = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep]
    eigenstates = eigenstates[:, keep]

    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0]*50e12 #Hz
    E1 = eigenvalues[1]*50e12 #Hz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators)
    T2R_values_Bz_short.append(T2R)
    T2E_values_Bz_short.append(T2E)

    #doing exactly the same for long range
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=6, tol=1e-15, maxiter=100000)

    #sort eigenvalues and states
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    #keep only positive
    keep = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep]
    eigenstates = eigenstates[:, keep]

    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0]*50e12 #Hz
    E1 = eigenvalues[1]*50e12 #Hz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, long_range=True)
    T2R_values_Bz_long.append(T2R)
    T2E_values_Bz_long.append(T2E)

Bz = Bz70mT #This is 17mT in the paper.
phi_values = np.linspace(-np.pi, np.pi, 20)

T2R_values_phi_short = []
T2E_values_phi_short = []
T2R_values_phi_long = []
T2E_values_phi_long = []
for phi in tqdm(phi_values):
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=6, tol=1e-15, maxiter=100000)


    #Sort eigenvalues and states
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    #Keep only positive
    keep = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep]
    eigenstates = eigenstates[:, keep]

    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0]*50e12 #Hz
    E1 = eigenvalues[1]*50e12 #Hz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators)
    
    T2R_values_phi_short.append(T2R)
    T2E_values_phi_short.append(T2E)

    #doing exactly the same for long range
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=6, tol=1e-15, maxiter=100000)

    #Sort eigenvalues and states
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    #Keep only positive
    keep = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep]
    eigenstates = eigenstates[:, keep]

    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0]*50e12 #Hz
    E1 = eigenvalues[1]*50e12 #Hz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, long_range=True)
    T2R_values_phi_long.append(T2R)
    T2E_values_phi_long.append(T2E)

# %%
'''
Plotting figure 11 from the paper.
'''
inverse_T2R_values_Bz_short = 1/np.array(T2R_values_Bz_short) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2E_values_Bz_short = 1/np.array(T2E_values_Bz_short) * 1e-9
inverse_T2R_values_Bz_long = 1/np.array(T2R_values_Bz_long) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2E_values_Bz_long = 1/np.array(T2E_values_Bz_long) * 1e-9
inverse_T2R_values_phi_short = 1/np.array(T2R_values_phi_short) * 1e-9
inverse_T2E_values_phi_short = 1/np.array(T2E_values_phi_short) * 1e-9
inverse_T2R_values_phi_long = 1/np.array(T2R_values_phi_long) * 1e-9
inverse_T2E_values_phi_long = 1/np.array(T2E_values_phi_long) * 1e-9
#Want a 1x2 figure with the first plot being T2 vs Bz and the second plot being T2 vs phi
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True, tight_layout=True)
axs[0].plot(Bz_values, inverse_T2R_values_Bz_short, color='tab:blue', linestyle='-')
axs[0].plot(Bz_values, inverse_T2E_values_Bz_short, color='tab:orange', linestyle='-')
axs[0].plot(Bz_values, inverse_T2R_values_Bz_long, color='tab:blue', linestyle='--')
axs[0].plot(Bz_values, inverse_T2E_values_Bz_long, color='tab:orange', linestyle='--')
axs[0].set_xlabel(r'$B_z$')
axs[0].set_ylabel(r'$1/T_2\ [ns^{-1}]$')
axs[0].grid()
axs[1].plot(phi_values, inverse_T2R_values_phi_short, color='tab:blue', linestyle='-')
axs[1].plot(phi_values, inverse_T2E_values_phi_short, color='tab:orange', linestyle='-')
axs[1].plot(phi_values, inverse_T2R_values_phi_long, color='tab:blue', linestyle='--')
axs[1].plot(phi_values, inverse_T2E_values_phi_long, color='tab:orange', linestyle='--')
axs[1].set_xlabel(r'$\phi$')
axs[1].grid()
plt.ylim(bottom=0, top=0.2)
plt.show()
# %%
'''
---------------------------------------------------------------------------
Reproducing figure 12 from the paper. Here we vary the chemical potential.
---------------------------------------------------------------------------
'''
from scipy.constants import electron_volt as eV
from scipy.constants import h
t_conversion = (eV/h)/(50e12) #50 meV in Joules
min_mu = -4.5e-3*t_conversion
max_mu = 3e-3*t_conversion
dmu_values = np.linspace(min_mu, max_mu, 150) #value of mu + 2t
mu_values = dmu_values - 2*t #values for mu

Bz = 0
phi = -np.pi/2

eigenvalues_Bz0 = []
eigenvalues_Bz70mT = []
T2R_Bz0 = []
T2E_Bz0 = []
T2R_Bz70mT = []
T2E_Bz70mT = []
spin_diff_Bz0 = []
spin_diff_Bz70mT = []
for mu in tqdm(mu_values):

    #first for Bz = 0 and phi = -pi/2
    Bz = 0
    phi = -np.pi/2
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=12, tol=1e-15, maxiter=100000)

    #removing negative eigenvalues and sorting
    which = eigenvalues >= 0
    eigenvalues = eigenvalues[which]
    eigenstates = eigenstates[:, which]
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    eigenvalues_Bz0.append(eigenvalues)

    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0]*50e12 #Hz
    E1 = eigenvalues[1]*50e12 #Hz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators)

    T2R_Bz0.append(T2R)
    T2E_Bz0.append(T2E)

    #Calculating difference in charge and spin between the two states
    site_states_0 = q0.reshape(N, 8)
    site_states_1 = q1.reshape(N, 8)
    spin_exp_0 = np.real(np.einsum('si,ij,sj->s', site_states_0.conj(), sigmaz@tauz, site_states_0))
    spin_exp_1 = np.real(np.einsum('si,ij,sj->s', site_states_1.conj(), sigmaz@tauz, site_states_1))
    spin_diff = np.linalg.norm(spin_exp_1 - spin_exp_0) #as in paper
    spin_diff_Bz0.append(spin_diff)

    Bz = Bz70mT
    phi = 0
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=12, tol=1e-15, maxiter=100000)
    #removing negative eigenvalues and sorting
    which = eigenvalues >= 0
    eigenvalues = eigenvalues[which]
    eigenstates = eigenstates[:, which]
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    eigenvalues_Bz70mT.append(eigenvalues)

    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0]*50e12 #Hz
    E1 = eigenvalues[1]*50e12 #Hz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators)

    T2R_Bz70mT.append(T2R)
    T2E_Bz70mT.append(T2E)

    #Calculating difference in charge and spin between the two states
    spin_diff = 0
    for site in range(N): #loop over sites
        site_state_0 = q0[8*site:8*(site+1)]
        site_state_1 = q1[8*site:8*(site+1)]
        spin_exp_0 = np.real(np.vdot(site_state_0, sigmaz @ tauz @ site_state_0))
        spin_exp_1 = np.real(np.vdot(site_state_1, sigmaz @ tauz @ site_state_1))

        spin_diff += (spin_exp_1 - spin_exp_0)**2

    spin_diff = np.sqrt(spin_diff) #as in paper
    spin_diff_Bz70mT.append(spin_diff)

#%%
'''
Plotting figure 12 from the paper.
2x1 plot with above plot being the energy spectrum and below the plot is T2 values. Shared x-axis
'''

#list of 6 tab:colors to use for energy spectrum
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']

fig, axs = plt.subplots(2, 1, figsize=(6, 8), sharex=True, tight_layout=True)

#plotting first the energy spectrum
eigenvalues_Bz0_arr = np.array(eigenvalues_Bz0).T
eigenvalues_Bz70mT_arr = np.array(eigenvalues_Bz70mT).T
for i in range(eigenvalues_Bz0_arr.shape[0]):
    axs[0].plot(mu_values, eigenvalues_Bz0_arr[i], color=colors[i], linestyle='--')
    axs[0].plot(mu_values, eigenvalues_Bz70mT_arr[i], color=colors[i], linestyle='-')
#adding a horizontal line at Delta
axs[0].axhline(y=Delta, color='tab:pink', linestyle='--')
axs[0].set_ylabel(r'$E$')
axs[0].set_ylim(bottom=0, top=0.0012)
axs[0].set_yticks([0, Delta], [r'$0$', r'$\Delta$'])
spin_diff_Bz0 = np.array(spin_diff_Bz0)
spin_diff_Bz70mT = np.array(spin_diff_Bz70mT)
#plotting the T2 values with the spin differences as a line scaled with the max T2 value
axs[1].plot(mu_values, spin_diff_Bz0*3, color='tab:blue', linestyle='--')
axs[1].plot(mu_values, spin_diff_Bz70mT*3, color='tab:blue', linestyle='-')
axs[1].scatter(mu_values, 1/np.array(T2R_Bz0) * 1e-9, edgecolors='tab:blue', marker='o', facecolors='none')
axs[1].scatter(mu_values, 1/np.array(T2E_Bz0) * 1e-9, edgecolors='tab:orange', marker='s', facecolors='none')
axs[1].scatter(mu_values, 1/np.array(T2R_Bz70mT) * 1e-9, edgecolors='tab:blue', marker='o', facecolors='tab:blue')
axs[1].scatter(mu_values, 1/np.array(T2E_Bz70mT) * 1e-9, edgecolors='tab:orange', marker='s', facecolors='tab:orange')
axs[1].set_ylabel(r'$1/T_2\ [ns^{-1}]$')
axs[1].set_ylim(bottom=0, top=0.6)
plt.xlabel(r'$\mu + 2t\ [meV]$')
plt.xticks([mu_values[0], -2*t, mu_values[-1]], [r'$-4.5$', r'$0$', r'$3.0$'])
plt.xlim(left=mu_values[0], right=mu_values[-1])
plt.show()

# %%
'''
Calculating a measure of commutativity between bath evolution and qubit coupling.
'''
R_vals = []
omega_n_vals = np.logspace(-3, 12, 100)
for omegan in omega_n_vals:
    mu = realistic_parameters['mu']
    phi = -np.pi/2
    Bz = 0 #Bz70mT

    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

    eigenvalues, eigenstates = H.diagonalize(k=12, tol=1e-15, maxiter=100000)

    #sort eigenvalues and states
    sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort]
    eigenstates = eigenstates[:, sort]

    #remove negative eigenvalues and states
    keep = np.where(eigenvalues > 0)[0]
    eigenvalues = eigenvalues[keep]
    eigenstates = eigenstates[:, keep]

    #pick out qubit states
    q0 = eigenstates[:, 0]
    q1 = eigenstates[:, 1]
    E0 = eigenvalues[0] #Hz
    E1 = eigenvalues[1] #Hz

    #Parameters for the spin bath
    mean_An = 4e9 #4 GHz
    var_An = (4e9) #4 GHz
    mean_bn = 4e10 #4 GHz
    var_bn = (2e9) #2 GHz
    var_omegan = 0.25*omegan #1 GHz

    system = SpinBathSystem(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=omegan, var_omegan=var_omegan, operators=operators)

    mean_effective_An = np.mean(system.effective_An)

    #system.effective_An = np.full_like(system.effective_An, mean_effective_An)

    #defining Hb hamiltonian 
    Hb = np.zeros((2**8, 2**8), dtype=np.complex128)
    #Defining V Hamiltonian
    V = np.zeros((2**8, 2**8), dtype=np.complex128)

    for i in range(7):
        V += system.effective_An[i]*operators.etaz @ operators.Iz[i]
        Hb += system.omegan[i]*system.operators.Iz[i]
        for j in range(i+1, 7):
            Hb += system.bn[i,j]*(
                operators.Iz[i] @ operators.Iz[j]+
                operators.Ix[i] @ operators.Ix[j]+
                operators.Iy[i] @ operators.Iy[j]
            )

    #calculating R
    commutator = Hb @ V - V @ Hb
    R = np.sqrt((commutator.conj().T @ commutator).trace())/(np.sqrt((Hb.conj().T @ Hb).trace())*np.sqrt((V.conj().T @ V).trace()))
    R_vals.append(R)

#plotting the results

plt.plot(omega_n_vals, R_vals)
plt.xscale("log")
plt.ylabel("R")
plt.xlabel("omega_n")
plt.show()

#printing the maximum R
print(f"Maximum R: {np.max(R_vals):.3e} at omega_n = {omega_n_vals[np.argmax(R_vals)]:.3e}")
# %%
