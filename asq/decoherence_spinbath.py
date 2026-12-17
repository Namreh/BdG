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

#Defining helper functions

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


def simulate_spinbath_decoherence(N_I, q0, q1, E0, E1, M, L, mean_An, var_An, mean_bn, var_bn, mean_omegan, var_omegan, operators, seed=42, long_range=False, mean_coupling = False):
    end_time = 1e-7
    steps = 1000
    dt = end_time / steps

    rng = np.random.default_rng(seed) #random number generator for reproducibility

    #time values corresponding to ending at 1e-6 seconds with 500 steps
    t_vals = np.linspace(0, end_time, steps+1)
    #Ramsey experiment first
    rho_01_ramsey = np.zeros(steps+1, dtype=np.complex128)
    rho_01_ramsey[0] = 0.5 * 20 #initial value of the off-diagonal element
    for _ in range(20):
        #create spin bath system
        if not long_range:
            system = SpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, rng=rng, mean_coupling=mean_coupling)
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
            system = SpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, rng=rng, mean_coupling=mean_coupling)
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
mean_bn = 6e7 #4 GHz
var_bn = 0.5*mean_bn #4 GHz
mean_omegan = 0.6e3 #1 GHz
var_omegan = 0.1e3 #1 GHz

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
Bz_values = np.linspace(0, Bz70mT, 21)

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

    longrange_An = mean_An/(2*L) #rescaling An for long range
    longrange_An_var = var_An/(2*L) #rescaling An for long range

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=longrange_An, var_An=longrange_An_var, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, long_range=True)
    T2R_values_Bz_long.append(T2R)
    T2E_values_Bz_long.append(T2E)

Bz = Bz70mT #This is 17mT in the paper.
phi_values = np.linspace(-np.pi, np.pi, 21)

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

    longrange_An = mean_An/(2*L) #rescaling An for long range
    longrange_An_var = var_An/(2*L) #rescaling An for long range

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=longrange_An, var_An=longrange_An_var, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, long_range=True)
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
# Plotting inverse decoherence times as a function of Bz
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4 / 2.9, right=1 - 0.2 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)
ax.scatter(Bz_values, inverse_T2E_values_Bz_short, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(Bz_values, inverse_T2E_values_Bz_long, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(Bz_values, inverse_T2R_values_Bz_short, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(Bz_values, inverse_T2R_values_Bz_long, marker='o', s=14, color='tab:blue', zorder=3)
ax.set_xlabel(r'$B_z \; [\mathrm{mT}]$')
ax.set_xticks([0, Bz70mT], labels=[r'$0$', r'$70$'])
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xlim(Bz_values[0], Bz_values[-1])
ax.set_ylim(0, 0.8)
fig.savefig('./plots/spinbath_decoherence_Bz_variation.pdf', format='pdf')
plt.show()


# Plotting inverse decoherence times as a function of phi
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4 / 2.9, right=1 - 0.2 / 2.9, top=1 - 0.08 / 1.93, bottom=0.42 / 1.93)
ax.scatter(phi_values, inverse_T2E_values_phi_short, marker='s', s=14, facecolors='none', edgecolors='tab:orange', zorder=2)
ax.scatter(phi_values, inverse_T2E_values_phi_long, marker='s', s=14, color='tab:orange', zorder=2)
ax.scatter(phi_values, inverse_T2R_values_phi_short, marker='o', s=14, facecolors='none', edgecolors='tab:blue', zorder=3)
ax.scatter(phi_values, inverse_T2R_values_phi_long, marker='o', s=14, color='tab:blue', zorder=3)
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=[r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(0, 0.8)
fig.savefig('./plots/spinbath_decoherence_phi_variation.pdf', format='pdf')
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
min_mu = -1e-3*t_conversion
max_mu = 4.5e-3*t_conversion
dmu_values = np.linspace(min_mu, max_mu, 100) #value of mu + 2t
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

fig, axs = plt.subplots(
    2, 1,
    figsize=(5.8, 3.0),
    sharex=True,
)

fig.subplots_adjust(
    left=0.4 / 5.8,
    right=1 - 0.2 / 5.8,
    top=1 - 0.08 / 3.0,
    bottom=0.42 / 3.0,
    hspace=0.02,
)
#plotting first the energy spectrum
eigenvalues_Bz0_arr = np.array(eigenvalues_Bz0).T
eigenvalues_Bz70mT_arr = np.array(eigenvalues_Bz70mT).T
for i in range(eigenvalues_Bz0_arr.shape[0]):
    axs[0].plot(dmu_values, eigenvalues_Bz0_arr[i], color=colors[i], linestyle='--', zorder=1)
    axs[0].plot(dmu_values, eigenvalues_Bz70mT_arr[i], color=colors[i], linestyle='-', zorder=1)
#adding a horizontal line at Delta
axs[0].axhline(y=Delta, color='tab:pink', linestyle='--', zorder=0)
axs[0].set_ylabel(r'$E$')
axs[0].set_ylim(bottom=0, top=0.0011)
axs[0].set_yticks([0, Delta], [r'$0$', r'$\Delta$'])
spin_diff_Bz0 = np.array(spin_diff_Bz0)
spin_diff_Bz70mT = np.array(spin_diff_Bz70mT)
#plotting the T2 values with the spin differences as a line scaled with the max T2 value
axs[1].plot(dmu_values, spin_diff_Bz0 * 8, color='tab:blue', linestyle='--', zorder=1)
axs[1].plot(dmu_values, spin_diff_Bz70mT * 8, color='tab:blue', linestyle='-', zorder=1)
axs[1].scatter(dmu_values, 1 / np.array(T2E_Bz0) * 1e-9, s=14, edgecolors='tab:orange', marker='s', facecolors='none', zorder=2)
axs[1].scatter(dmu_values, 1 / np.array(T2E_Bz70mT) * 1e-9, s=14, edgecolors='tab:orange', marker='s', facecolors='tab:orange', zorder=2)
axs[1].scatter(dmu_values, 1 / np.array(T2R_Bz0) * 1e-9, s=14, edgecolors='tab:blue', marker='o', facecolors='none', zorder=3)
axs[1].scatter(dmu_values, 1 / np.array(T2R_Bz70mT) * 1e-9, s=14, edgecolors='tab:blue', marker='o', facecolors='tab:blue', zorder=3)
axs[1].set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')
axs[1].set_ylim(bottom=0, top=2.2)
axs[1].set_xlabel(r'$\mu+2t \;[\mathrm{meV}]$')
axs[1].set_xlim(dmu_values[0], dmu_values[-1])
axs[1].set_xticks([dmu_values[0], 0, dmu_values[-1]], [r'$-1$', r'$0$', r'$4.5$'])
#greying out non-relevant areas
axs[0].axvspan(xmin=-0.6e-3*t_conversion, xmax=-0.1e-3*t_conversion, color="black", alpha=0.25)
axs[1].axvspan(xmin=-0.6e-3*t_conversion, xmax=-0.1e-3*t_conversion, color="black", alpha=0.25)
axs[0].axvspan(xmin=0.4e-3*t_conversion, xmax=1.55e-3*t_conversion, color="black", alpha=0.25)
axs[1].axvspan(xmin=0.4e-3*t_conversion, xmax=1.55e-3*t_conversion, color="black", alpha=0.25)
axs[0].axvspan(xmin=2.2e-3*t_conversion, xmax=3.6e-3*t_conversion, color="black", alpha=0.25)
axs[1].axvspan(xmin=2.2e-3*t_conversion, xmax=3.6e-3*t_conversion, color="black", alpha=0.25)

for ax, label in zip(axs, [r'$(a)$', r'$(b)$']):
    ax.text(
        0.95, 0.45, label,
        transform=ax.transAxes,
        ha='left',
        va='top',
    )

#adding a descriptive legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
axs[0].legend([(Line2D([0], [0], color=colors[0]), Line2D([0], [0], color=colors[1])),
               tuple(Line2D([0], [0], color=colors[c]) for c in range(2, 6)),
               Line2D([0], [0], color='tab:pink', linestyle='--')],
              ['qubit levels', 'higher levels', r'$\Delta$'],
              loc='lower right', bbox_to_anchor=(0.85, 0.0), ncol=1, frameon=False, handlelength=3,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
axs[1].legend([Line2D([0], [0], color='tab:blue', marker='o', linestyle='none'),
               Line2D([0], [0], color='tab:orange', marker='s', linestyle='none'),
               Line2D([0], [0], color='tab:blue', linestyle='-'),
               Line2D([0], [0], color='k', marker='o', markerfacecolor='none', linestyle='--'),
               Line2D([0], [0], color='k', marker='o', linestyle='-'),
               Patch(facecolor='black', alpha=0.25)],
              ['Ramsey', 'Hahn echo', r'scaled $\delta S_z$', r'$B_z=0$, $\phi=-\pi/2$', r'$B_z^{70\mathrm{mT}}$, $\phi=0$', 'merged with continuum'],
              loc='upper center', ncol=2, frameon=False, handlelength=2.5, bbox_to_anchor=(0.55, 1.0))

fig.savefig(
    './plots/spinbath_spectrum_and_decoherence_mu_variation.pdf',
    format='pdf',
)
fig.savefig('./plots/spinbath_spectrum_and_decoherence_mu_variation.pdf', format='pdf')
plt.show()

# %%
'''
Calculating a measure of commutativity between bath evolution and qubit coupling.
'''
R_vals = []
bn_vals = [4*10**6, 4*10**7, 4*10**8, 4*10**9, 4*10**10] #varying bn from 1 MHz to 10 GHz
for bn in tqdm(bn_vals):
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
    mean_bn = bn #4 GHz
    var_bn = 0.5*bn #2 GHz
    omegan = 0.6e6 #1 GHz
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

plt.plot(bn_vals, R_vals)
plt.xscale("log")
plt.ylabel("R")
plt.xlabel("bn")
plt.show()

#printing the maximum R
print(f"Maximum R: {np.max(R_vals):.3e} at bn = {bn_vals[np.argmax(R_vals)]:.3e}")
# %%
'''
Analysis of b_mn dependence of T2. We create a log plot of T2 vs avg b_mn.
'''
T2E_values_b = []
T2R_values_b = []
b_values = np.logspace(1, 12, 25) #varying bn from 1 MHz to 10 GHz

#reseting parameters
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

mean_An = 4e9 #4 GHz
var_An = 4e9 #4 GHz
mean_omegan = 0.6e3 #1 GHz
var_omegan = 0.1e3 #1 GHz
operators = SpinBathOperators(N_I=7)

for mean_bn in tqdm(b_values):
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

    var_bn = 0.5*mean_bn #4 GHz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators)
    
    T2R_values_b.append(T2R)
    T2E_values_b.append(T2E)

#Doing exactly the same only for An the same for all nuclei
mean_An = 4e9 #4 GHz
var_An = 0 #4 GHz
mean_omegan = 0.6e3 #1 GHz
var_omegan = 0.1e3 #1 GHz
operators = SpinBathOperators(N_I=7)

T2R_values_b_const = []
T2E_values_b_const = []

for mean_bn in tqdm(b_values):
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

    var_bn = 0.5*mean_bn #4 GHz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators)
    
    T2R_values_b_const.append(T2R)
    T2E_values_b_const.append(T2E)


#Doing exactly the same only with effective An = mean effective An
mean_An = 4e9 #4 GHz
var_An = 0 #4 GHz
mean_omegan = 0.6e3 #1 GHz
var_omegan = 0.1e3 #1 GHz
operators = SpinBathOperators(N_I=7)

T2R_values_b_mean_eff = []
T2E_values_b_mean_eff = []

for mean_bn in tqdm(b_values):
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

    var_bn = 0.5*mean_bn #4 GHz

    T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, mean_omegan=mean_omegan, var_omegan=var_omegan, operators=operators, mean_coupling=True)
    
    T2R_values_b_mean_eff.append(T2R)
    T2E_values_b_mean_eff.append(T2E)
# %%
#plotting the resulting T2 values as a function of avg bn with log scale on the x axis

#convert to 1/T2 values in ns^-1
inverse_T2R_values_b = 1/np.array(T2R_values_b) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2E_values_b = 1/np.array(T2E_values_b) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2R_values_b_const = 1/np.array(T2R_values_b_const) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2E_values_b_const = 1/np.array(T2E_values_b_const) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2R_values_b_mean_eff = 1/np.array(T2R_values_b_mean_eff) * 1e-9 #convert from s^-1 to ns^-1
inverse_T2E_values_b_mean_eff = 1/np.array(T2E_values_b_mean_eff) * 1e-9 #convert from s^-1 to ns^-1

fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(
    left=0.5 / 2.9,
    right=1 - 0.15 / 2.9,
    top=1 - 0.08 / 1.93,
    bottom=0.42 / 1.93,
)

ax.plot(b_values, inverse_T2R_values_b, label='Ramsey', color='tab:blue')
ax.plot(b_values, inverse_T2E_values_b, label='Hahn echo', color='tab:orange')
ax.plot(b_values, inverse_T2R_values_b_const, label=r'Ramsey (constant $A_n$)', color='tab:blue', linestyle='--')
ax.plot(b_values, inverse_T2E_values_b_const, label=r'Hahn echo (constant $A_n$)', color='tab:orange', linestyle='--')
ax.plot(b_values, inverse_T2R_values_b_mean_eff, label=r'Ramsey (mean effective $A_n$)', color='tab:blue', linestyle='dotted')
ax.plot(b_values, inverse_T2E_values_b_mean_eff, label=r'Hahn echo (mean effective $A_n$)', color='tab:orange', linestyle='dotted')

ax.set_xscale('log')
ax.set_xlim(b_values[0], b_values[-1])
ax.set_xlabel(r'$\langle b_{mn} \rangle \; [\mathrm{Hz}]$')
ax.set_ylabel(r'$1/T_2\;[\mathrm{ns}^{-1}]$')

from matplotlib.lines import Line2D
ax.legend([Line2D([0], [0], color='k', linestyle='-'),
           Line2D([0], [0], color='k', linestyle='--'),
           Line2D([0], [0], color='k', linestyle=':'),
           Line2D([0], [0], color='tab:blue'),
           Line2D([0], [0], color='tab:orange')],
          [r'std $=4\,\mathrm{GHz}$', r'std $=0$', r'$A_n^{\mathrm{eff}}=\langle A_n^{\mathrm{eff}}\rangle$', 'Ramsey', 'Hahn echo'],
          loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=2.5)

fig.savefig('./plots/spinbath_decoherence_b_variation.pdf', format='pdf', bbox_inches='tight')
plt.show()
# %%
'''
Analysis of the development of the nuclear bath for three different values of the average b_mn.
'''

bns = [4e3, 4e7, 4e9] #three different values of b_mn to analyze

fields = []
Iz_projections = []

comparison_seed = 42

for mean_bn in tqdm(bns):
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

    var_bn = 0.5*mean_bn #4 GHz

    #intialize spin bath system
    system = SpinBathSystem(
        N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L,
        mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn,
        mean_omegan=mean_omegan, var_omegan=var_omegan,
        operators=operators, rng=np.random.default_rng(comparison_seed)
    )

    #evolve the system and record the coupling with the qubit over time
    tau_values = np.linspace(0, 2e-3, 10000) #time values to evolve the system over
    initial_state = system.state.copy()
    iz_projections = np.empty((len(tau_values), system.N_I))
    effective_field = np.empty((len(tau_values), system.N_I), dtype=complex)

    for i, tau in enumerate(tau_values):
        system.state = initial_state.copy()
        system.evolve_state(tau)
        iz_projections[i] = system.get_iz_projections()
        effective_field[i] = system.get_effective_field()

    total_effective_field = 0.5 * np.sum(effective_field, axis=1)
    Iz_projections.append(iz_projections)

    fields.append(total_effective_field)
#%%
#plot the resulting field over time for the three instances
plt.figure(figsize=(4,3))
for i, mean_bn in enumerate(bns):
    plt.plot(tau_values*1e9, np.real(fields[i]), label=f'$b_{{mn}} = {mean_bn:.0e}$ Hz')
plt.xlabel(r'$\tau \; [\mathrm{ns}]$')
plt.ylabel(r'$\sum_n A_n \cdot I^z_n$ [Hz]')
plt.legend()
plt.show()

#plot the trajectories of Iz projections for the three instances.
#Same color within one instance.
plt.figure(figsize=(4,3))
for i, mean_bn in enumerate(bns):
    for n in range(7):
        plt.plot(tau_values*1e6, Iz_projections[i][:, n], label=f'$b_{{mn}} = {mean_bn:.0e}$ Hz, $n={n}$', color=f'C{i}', alpha=0.5)
plt.xlabel(r'$\tau \; [\mu s]$')
plt.ylabel(r'$\langle I_{z,n} \rangle$')
plt.show()
# %%
'''
Correlation of the nuclear bath

'''