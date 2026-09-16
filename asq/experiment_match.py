'''
Here we want to verify the matching of parameters with experiment.
'''
#%%
import numpy as np
import matplotlib.pyplot as plt
from asq import Hamiltonian, charge_expectation, spin_expectation, track_eigenstates
from tqdm import tqdm
plt.style.use('../style.mplstyle')
#importing constant the electron volt
from scipy.constants import electron_volt as eV
from scipy.constants import h

#defining the physical parameters of the system
physical_length = 200e-9 #200 nm
physical_width = 100e-9 #100 nm
spin_orbit_length = 50e-9 #50 nm

#defining the definite parameters of the system
L = 69  #Length of normal region
M = 500 #Length of superconducting region on each side
N = 2*M + L #Total length of the wire
t = 1.0   #Hopping units 50THz as pairing should be 50GHz
Delta = 1e-3*t #Pairing strength
a = physical_length/L #Lattice spacing

#The parameters of alpha, alpha_prime and mu_prime are found from 
# analytical calculations. These are also given as approximate in 
# the paper, so there is discrepancy between their and our values.
alpha = (a / spin_orbit_length)*t
alpha_prime = (16*a**2 / (3*physical_width*spin_orbit_length))*t
mu_prime = (3*np.pi**2* a**2 /(2*physical_width**2))*t
print(f"alpha: {alpha}, alpha_prime: {alpha_prime}, mu_prime: {mu_prime}")

#mu and r was chosen to match experimental data. Here we may change values
offset = (2e-3*eV/h)/(50e12) #this is offset from -2t to match 2meV
mu = -(2+offset)*t #Chemical potential
r = 0.05 #Reduced transmittivity

#Then Bz is recognized as physical magnetic field by comparison of qubit frequency.
Bz = 2.3e-4*t #This is 70mT in the paper.

#defining the realistics parameters in a dictionary for export
realistic_parameters = {
    "physical_length": physical_length,
    "physical_width": physical_width,
    "spin_orbit_length": spin_orbit_length,
    "L": L,
    "M": M,
    "N": N,
    "a": a,
    "t": t,
    "Delta": Delta,
    "alpha": alpha,
    "alpha_prime": alpha_prime,
    "mu_prime": mu_prime,
    "mu": mu,
    "r": r,
    "Bz70mT": Bz
}

if __name__ == "__main__":
    phi_vals = np.linspace(-np.pi, np.pi, 50) #Phase difference values


    eigenvalues_list = []
    eigenstates_list = []

    for phi in tqdm(phi_vals):
        H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #Defining the TB Hamiltonian

        eigenvalues, eigenstates = H.diagonalize(k=12) #Diagonalizing the Hamiltonian

        #remove negative eigenvalues
        which = eigenvalues >= 0
        eigenvalues = eigenvalues[which]
        #sort
        eigensstates = eigenstates[:, which]
        sort = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[sort]
        eigenstates = eigensstates[:, sort]

        eigenvalues_list.append(eigenvalues)
        eigenstates_list.append(eigenstates)

    #finding the difference between the two lowest eigenvalues at 3pi/2
    where_phi = np.argmin(np.abs(phi_vals - 3*np.pi/2))
    eigenvalues_at_3pi_over_2 = eigenvalues_list[where_phi]
    energy_difference = (eigenvalues_at_3pi_over_2[1] - eigenvalues_at_3pi_over_2[0]) * 50e3
    print(f"Energy difference at 3pi/2: {energy_difference} GHz")

    #plotting the resulting spectrum
    eigenvalues_array = np.array(eigenvalues_list)
    plt.figure(figsize=(8,6))
    plt.plot(phi_vals, eigenvalues_array)
    plt.xlabel(r'$\phi$')
    plt.ylabel(r'$E$')
    #vertical line at -pi/2
    plt.axvline(x=-np.pi/2, color='r', linestyle='--', label='-pi/2')
    plt.show()

    eigenstates_array = np.array(eigenstates_list)
    #Tracking eigenstates
    track_eigenstates(eigenstates_array, extra_lists=[eigenvalues_array], extra_weights=[0])

    #calculating qubit frequency for all phi values
    q0 = eigenstates_array[:, :, 0] #ground state
    q1 = eigenstates_array[:, :, 1] #first excited state
    e0 = eigenvalues_array[:, 0] #ground state energy
    e1 = eigenvalues_array[:, 1] #first excited state energy

    qubit_frequencies = (e1 - e0)*50e3 #GHz

    #calculating difference in total spin expectation values
    spin_differences = []
    charge_differences = []
    for i in range(len(phi_vals)):
        spin_q0 = spin_expectation(q0[i])
        spin_q1 = spin_expectation(q1[i])
        spin_difference = np.abs(spin_q1 - spin_q0)
        spin_differences.append(spin_difference)
        charge_q0 = charge_expectation(q0[i])
        charge_q1 = charge_expectation(q1[i])
        charge_difference = np.abs(charge_q1 - charge_q0)
        charge_differences.append(charge_difference)
    
    #plot the the
    #plotting the resulting spectrum
    plt.figure(figsize=(8,6))
    plt.plot(phi_vals, eigenvalues_array)
    plt.xlabel(r'$\phi$')
    plt.ylabel(r'$E$')
    plt.show()

    qubit_frequencies_70mT = qubit_frequencies.copy()
    spin_differences_70mT = spin_differences.copy()
    charge_differences_70mT = charge_differences.copy()

    Bz17mT = (17/70)*Bz
    qubit_frequencies_17mT = []
    spin_differences_17mT = []
    charge_differences_17mT = []
    qubit_frequencies_0mT = []
    spin_differences_0mT = []
    charge_differences_0mT = []
    #looping over different phi values for other Bz values
    for phi in tqdm(phi_vals):
        #for Bz = 17mT
        H_17mT = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz17mT, r, M, L, phi, Delta)
        eigenvalues_17mT, eigenstates_17mT = H_17mT.diagonalize(k=12)
        which_17mT = eigenvalues_17mT >= 0
        eigenvalues_17mT = eigenvalues_17mT[which_17mT]
        eigenstates_17mT = eigenstates_17mT[:, which_17mT]
        sort_17mT = np.argsort(eigenvalues_17mT)
        eigenvalues_17mT = eigenvalues_17mT[sort_17mT]
        eigenstates_17mT = eigenstates_17mT[:, sort_17mT]
        q0_17mT = eigenstates_17mT[:, 0]
        q1_17mT = eigenstates_17mT[:, 1]
        e0_17mT = eigenvalues_17mT[0]
        e1_17mT = eigenvalues_17mT[1]
        qubit_frequency_17mT = (e1_17mT - e0_17mT)*50e3
        qubit_frequencies_17mT.append(qubit_frequency_17mT)
        spin_q0_17mT = spin_expectation(q0_17mT)
        spin_q1_17mT = spin_expectation(q1_17mT)
        spin_difference_17mT = np.abs(spin_q1_17mT - spin_q0_17mT)
        spin_differences_17mT.append(spin_difference_17mT)
        charge_q0_17mT = charge_expectation(q0_17mT)
        charge_q1_17mT = charge_expectation(q1_17mT)
        charge_difference_17mT = np.abs(charge_q1_17mT - charge_q0_17mT)
        charge_differences_17mT.append(charge_difference_17mT)

        #for Bz = 0mT
        H_0mT = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, 0, r, M, L, phi, Delta)
        eigenvalues_0mT, eigenstates_0mT = H_0mT.diagonalize(k=12)
        which_0mT = eigenvalues_0mT >= 0
        eigenvalues_0mT = eigenvalues_0mT[which_0mT]
        eigenstates_0mT = eigenstates_0mT[:, which_0mT]
        sort_0mT = np.argsort(eigenvalues_0mT)
        eigenvalues_0mT = eigenvalues_0mT[sort_0mT]
        eigenstates_0mT = eigenstates_0mT[:, sort_0mT]
        q0_0mT = eigenstates_0mT[:, 0]
        q1_0mT = eigenstates_0mT[:, 1]
        e0_0mT = eigenvalues_0mT[0]
        e1_0mT = eigenvalues_0mT[1] 
        quibt_frequency_0mT = (e1_0mT - e0_0mT)*50e3
        qubit_frequencies_0mT.append(quibt_frequency_0mT)
        spin_q0_0mT = spin_expectation(q0_0mT)
        spin_q1_0mT = spin_expectation(q1_0mT)
        spin_difference_0mT = np.abs(spin_q1_0mT - spin_q0_0mT)
        spin_differences_0mT.append(spin_difference_0mT)
        charge_q0_0mT = charge_expectation(q0_0mT)
        charge_q1_0mT = charge_expectation(q1_0mT)
        charge_difference_0mT = np.abs(charge_q1_0mT - charge_q0_0mT)
        charge_differences_0mT.append(charge_difference_0mT)
    
    #plot the resulting spectrum of qubit frequencies
    #three plots in one -> corresponds to FIGURE 8 in the paper
    fig, axs = plt.subplots(3, 1, figsize=(8, 5), sharex=True)
    axs[0].plot(phi_vals, qubit_frequencies, color='tab:blue', linestyle='-')
    axs[0].plot(phi_vals, qubit_frequencies_17mT, color='tab:orange', linestyle='dotted')
    axs[0].plot(phi_vals, qubit_frequencies_0mT, color='tab:green', linestyle='--')
    axs[1].plot(phi_vals, spin_differences, color='tab:blue', linestyle='-')
    axs[1].plot(phi_vals, spin_differences_17mT, color='tab:orange', linestyle='dotted')
    axs[1].plot(phi_vals, spin_differences_0mT, color='tab:green', linestyle='--')
    axs[2].plot(phi_vals, charge_differences, color='tab:blue', linestyle='-')
    axs[2].plot(phi_vals, charge_differences_17mT, color='tab:orange', linestyle='dotted')
    axs[2].plot(phi_vals, charge_differences_0mT, color='tab:green', linestyle='--')
    axs[0].set_ylabel(r'$f_{01} \; [GHz]$')
    axs[0].grid()
    axs[1].set_ylabel(r'$\delta S_z$')
    axs[1].grid()
    axs[2].set_ylabel(r'$\delta q$')
    axs[2].grid()
    plt.xlabel(r'$\Phi$')
    plt.xticks([-np.pi, 0, np.pi], [r'$-\pi$', r'$0$', r'$\pi$'])
    plt.xlim([-np.pi, np.pi])
    plt.grid()
    plt.show()

# %%
