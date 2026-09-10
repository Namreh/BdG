'''
---------------------------------------------------------------------------------------------------------------------------------------
Reproduction of spin bath decoherence calculation results found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
plt.style.use('../style.mplstyle')
from tqdm import tqdm
from asq import Hamiltonian, SpinBathSystem, SpinBathOperators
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

def simulate_spinbath_decoherence(N_I, q0, q1, E0, E1, M, L, mean_An, var_An, mean_bn, var_bn, omegan, operators):
    end_time = 1e-6
    steps = 100
    dt = end_time / steps

    #time values corresponding to ending at 1e-6 seconds with 500 steps
    t_vals = np.linspace(0, end_time, steps+1)
    #Ramsey experiment first
    rho_01_ramsey = np.zeros(steps+1, dtype=np.complex128)
    rho_01_ramsey[0] = 0.5 * 20 #initial value of the off-diagonal element
    for _ in tqdm(range(20)):
        #create spin bath system
        system = SpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, omegan=omegan, operators=operators, rng=rng)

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
    rho_01_hahn[0] = 0.5 *20 #initial value of the off-diagonal element
    for _ in tqdm(range(20)):
        #create spin bath system
        system = SpinBathSystem(N_I=N_I, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, omegan=omegan, operators=operators, rng=rng)
        initial_state = system.state.copy() #save initial state

        for i, tau in enumerate(tau_values[1:]):
            print(tau)
            system.evolve_state(tau/2) #evolve first tau/2

            system.pi_rotation() #apply pi pulse

            system.evolve_state(tau/2) #evolve last tau/2

            #finding off-diagonal element of the density matrix
            rho_01_hahn[i+1] += system.get_off_diagonal()

            system.state = initial_state.copy() #reset state for next tau
            
    rho_01_hahn = rho_01_hahn / 20 #average over 20 runs

    #find T2 from the Hahn echo experiment
    T2E = find_T2(tau_values, rho_01_hahn)

    #plotting the evolution of the off-diagonal element of the density matrix for both experiments
    plt.figure(figsize=(8, 4))
    plt.plot(t_vals, np.abs(rho_01_ramsey), label='Ramsey')
    plt.plot(tau_values, np.abs(rho_01_hahn), label='Hahn Echo')
    plt.xlabel('Time [s]')
    plt.ylabel(r'$|\rho_{01}|$')
    plt.title('Evolution of off-diagonal element of density matrix')
    plt.legend()
    plt.grid()
    plt.show()

    return T2R, T2E

#%%
'''
Testing spin bath implementation
'''

t = 1                   #Hopping units 50THz as pairing should be 50GHz
Delta = 1e-3*t          #Pairing strength 
mu = -2.01*t            #Chemical potential
r = 0.05
L = 69
M = 500
N = 2*M + L

phi = 0
Bz = 8e-4*t #should correspond to 70mT

#assuming the above expressions are correct. The below values are said to be approx
alpha = 0.05797102*t     #Spin-orbit approx!
alpha_prime = 0.00896*t    #Interband spin-orbit approx!
mu_prime = 0.001*t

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
E0 = eigenvalues[0]*10e12 #Hz
E1 = eigenvalues[1]*10e12 #Hz

print(f"Qubit energy splitting: {(E1-E0)/2:.3e} Hz")

mean_An = 4e9 #4 GHz
var_An = 4e9 #4 GHz
mean_bn = 4e9 #4 GHz
var_bn = 2e9 #2 GHz
omegan = 1e9 #1 GHz

#create operators for the spin bath, saves computation
operators = SpinBathOperators(N_I=7)

T2R, T2E = simulate_spinbath_decoherence(N_I=7, q0=q0, q1=q1, E0=E0, E1=E1, M=M, L=L, mean_An=mean_An, var_An=var_An, mean_bn=mean_bn, var_bn=var_bn, omegan=omegan, operators=operators)
print(f"T2 from Ramsey experiment: {T2R:.3e} s")
print(f"T2 from Hahn echo experiment: {T2E:.3e} s")
# %%
