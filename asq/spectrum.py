'''
---------------------------------------------------------------------------------------------------------------------------------------
Reproduction of results found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
#Importing libraries
import numpy as np
import scipy as sp
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D 
from tqdm import tqdm
from asq import Hamiltonian, track_eigenstates, spin_expectation, charge_expectation #importing the needed functions from asq.py
ev = sp.constants.electron_volt #Electron volt

plt.style.use('../style.mplstyle')

colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:brown', 'tab:pink', 'tab:purple', 'tab:gray', 'tab:olive', 'tab:cyan', 'red', 'blue', 'black'] #colors for plotting

#DEFINING NEEDED PAULI MATRICES AND OPERATORS

#Defining the Pauli matrices in 2x2 form - works as global variables
pauli0 = np.eye(2) #identity matrix
paulix = np.array([[0, 1], [1, 0]])
pauliy = np.array([[0, -1j], [1j, 0]])
pauliz = np.array([[1, 0], [0, -1]])

#Spin pauli matrices in 8x8 form i.e. I_nambu x I_band x sigma_spin
sigmaz = np.kron(pauli0, np.kron(pauli0, pauliz))
sigmax = np.kron(pauli0, np.kron(pauli0, paulix))
sigmay = np.kron(pauli0, np.kron(pauli0, pauliy))

#Band pauli matrices in 8x8 form
rhoz = np.kron(pauli0, np.kron(pauliz, pauli0))
rhox = np.kron(pauli0, np.kron(paulix, pauli0))
rhoy = np.kron(pauli0, np.kron(pauliy, pauli0))

#Nambu pauli matrices in 8x8 form
tauz = np.kron(pauliz, np.kron(pauli0, pauli0))
taux = np.kron(paulix, np.kron(pauli0, pauli0))
tauy = np.kron(pauliy, np.kron(pauli0, pauli0))

subband_select = np.kron(pauli0, np.kron(pauli0 + pauliz, pauli0)) # projects to one subband. note that this gives 2*mu'

#%%
'''
Reproducing Fig 1 in the paper. Dispersion relation infinite semiconductor.
'''

t = 1.0             #Hopping amplitude
alpha = 0.1         #Spin-orbit
alpha_prime = 0.01  #Interband spin-orbit
mu = -1.99          #Chemical potential
mu_prime = 0.01     #Second band chemical potential

#The Hamiltonian in k-space without Bz and Delta.
def Hk(k):
    return -(2*t*np.cos(k)+mu)*tauz + 2*alpha*np.sin(k)*sigmaz + mu_prime*subband_select@tauz + alpha_prime*sigmay@tauz@rhoy

#k-values to diagonalize for
k_values = np.linspace(-np.pi/10, np.pi/10, 1000)

energies = []
states = []
for k in k_values:
    H_k = Hk(k)
    eigenvalues_k, eigenstates_k = np.linalg.eigh(H_k)
    energies.append(eigenvalues_k)
    states.append(eigenstates_k)

energies = np.array(energies)
energies = energies.reshape(len(k_values), 8)
states = np.array(states)
states = states.reshape(len(k_values), 8, 8)

#Tracking eigenstates to make them continuous similar as before
for i in range(1, len(states)):
    overlap = np.abs(np.dot(states[i-1].conj().T, states[i]))
    row_ind, col_ind = linear_sum_assignment(-overlap)
    energies[i] = energies[i][col_ind]
    states[i] = states[i][:, col_ind]

spin_expectation_values = []
charge_expectation_values = []
#Calculating the spin expectation values for each eigenstate
for i in range(len(states)):
    for j in range(len(states[i])):
        state = states[i][:, j]
        spin = spin_expectation(state)
        spin_expectation_values.append(spin)
        charge = charge_expectation(state)
        charge_expectation_values.append(charge)
spin_expectation_values = np.array(spin_expectation_values)
spin_expectation_values = spin_expectation_values.reshape(len(k_values), 8)
charge_expectation_values = np.array(charge_expectation_values)
charge_expectation_values = charge_expectation_values.reshape(len(k_values), 8)

#calculating the dispersion without spin-orbit coupling
alpha_prime = 0.0

energies_no_so = []
states_no_so = []
for k in k_values:
    H_k = Hk(k)
    eigenvalues_k, eigenstates_k = np.linalg.eigh(H_k)
    energies_no_so.append(eigenvalues_k)
    states_no_so.append(eigenstates_k)

energies_no_so = np.array(energies_no_so)
energies_no_so = energies_no_so.reshape(len(k_values), 8)
states_no_so = np.array(states_no_so)
states_no_so = states_no_so.reshape(len(k_values), 8, 8)

#tracking no_so states
for i in range(1, len(states_no_so)):
    overlap = np.abs(np.dot(states_no_so[i-1].conj().T, states_no_so[i]))
    row_ind, col_ind = linear_sum_assignment(-overlap)
    energies_no_so[i] = energies_no_so[i][col_ind]
    states_no_so[i] = states_no_so[i][:, col_ind]

#rearranging the energies of no_so to match full
energies_no_so = energies_no_so[:, [0, 1, 2, 3, 4, 6, 5, 7]]

#plotting the dispersion relation and spin expectation values
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
for c, i in enumerate([4,5,6,7]):
    ax.plot(k_values, energies[:, i], color=colors[c])
    ax.plot(k_values, energies_no_so[:, i], linestyle='--', color=colors[c])
ax.axhline(0, color='k', alpha=0.3, linestyle='-')
ax.set_xlabel(r'$k$')
ax.set_ylabel(r'$E$')
ax.set_ylim(-0.025, 0.1)
ax.set_yticks([0])
ax.set_xlim(-np.pi/10, np.pi/10)
#adding vertical lines at fermi points
#adding dots at fermi points
ax.axvline(-0.1482, color='k', alpha=0.5, linestyle=':')
ax.axvline(-0.243, color='k', alpha=0.5, linestyle=':')
ax.yaxis.set_label_coords(-0.075, 0.5)
ax.set_xticks([-np.pi/10, 0, np.pi/10], labels=[r'$-\pi/10$', r'$0$', r'$\pi/10$'])
plt.savefig('./plots/dispersion_relation.pdf', format='pdf')
plt.show()

fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
for c, i in enumerate([4, 5, 6, 7]):
    ax.plot(k_values, spin_expectation_values[:, i], color=colors[c])
ax.set_xlabel(r'$k$')
ax.set_ylabel(r'$S_z$')
ax.set_yticks([-1, 0, 1], labels=[r'$-\hbar/2$', r'$0$', r'$\hbar/2$'])
ax.set_xlim(-np.pi/10, np.pi/10)
ax.yaxis.set_label_coords(-0.075, 0.5)
ax.axvline(-0.1482, color='k', alpha=0.5, linestyle=':')
ax.axvline(-0.243, color='k', alpha=0.5, linestyle=':')
ax.set_xticks([-np.pi/10, 0, np.pi/10], labels=[r'$-\pi/10$', r'$0$', r'$\pi/10$'])
plt.savefig('./plots/dispersion_spin_expectation_values.pdf', format='pdf')
plt.show()

#Legend to go with the ones above
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color=colors[c]) for c in range(4)]
handles += [Line2D([0], [0], color='k'), Line2D([0], [0], color='k', linestyle='--')]
labels = ['band 1', 'band 2', 'band 3', 'band 4', r"$\alpha'\neq 0$", r"$\alpha'=0$"]
fig.legend(handles, labels, loc='center', ncol=6, frameon=False, handlelength=1.5, columnspacing=1.2)
plt.savefig('./plots/dispersion_legend.pdf', format='pdf', bbox_inches='tight')
plt.show()
#%%
'''
Reproducing Fig 2 in the paper. First r=0.00 and then r=0.06.
'''
#Defining parameters as fig 2 in the paper for reproducing
t = 1.0                 #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -1.99  #Chemical potential Here different from printed paper to work
mu_prime = 1e-2*t       #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 1000                #Number of sites for left and right
L = 200                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength
Bz = 0.0                #Zeeman field

phi_values = np.linspace(-np.pi, np.pi, 500) #phi values to sweep over

eigenvalues_list = []
eigenstates_list = []

#Sweeping over phase differences
for p in tqdm(phi_values, desc="Computing eigenvalues for r=0.00 over phi values"):
    # Recreating the Hamiltonian with the updated phi
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, p, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize(k=12)

    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    #remove negative eigenvalue states
    which = eigenvalues >= 0
    eigenvalues = eigenvalues[which]
    eigenstates = eigenstates[:, which]

    #adding the ordered eigenvalues and eigenstates to lists
    eigenvalues_list.append(eigenvalues)
    eigenstates_list.append(eigenstates)


eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#finding spin expectation values
spins_pure = []
for states in eigenstates_array:
    spin_at_phi = []
    for state in states.T:
        spin = spin_expectation(state)
        spin_at_phi.append(spin)
    spins_pure.append(spin_at_phi)
spins = np.array(spins_pure)

#finding charge expectation values
charges_pure = []
for states in eigenstates_array:
    charges_at_phi = []
    for state in states.T:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_pure.append(charges_at_phi)
charges = np.array(charges_pure)

#Tracking eigenstates
track_eigenstates(eigenstates_array, extra_lists=[eigenvalues_array, spins, charges])

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_pure = []
abs_eigenstates_pure = []
abs_spins_pure = []
abs_charges_pure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if np.all(eigenvalues_array[:, i] >= 0) & (np.all(eigenvalues_array[:, i] < Delta+1e-4)):
        abs_eigenvals_pure.append(eigenvalues_array[:, i])
        abs_eigenstates_pure.append(eigenstates_array[:, :, i])
        abs_spins_pure.append(spins[:, i])
        abs_charges_pure.append(charges[:, i])

#sort the eigenvals and eigenstates by size of eigenvals
abs_eigenvals_pure = np.array(abs_eigenvals_pure)
abs_eigenstates_pure = np.array(abs_eigenstates_pure)
abs_spins_pure = np.array(abs_spins_pure)
abs_charges_pure = np.array(abs_charges_pure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_pure = np.argsort(np.mean(abs_eigenvals_pure, axis=1))
abs_eigenvals_pure = abs_eigenvals_pure[order_pure]
abs_eigenstates_pure = abs_eigenstates_pure[order_pure]
abs_spins_pure = abs_spins_pure[order_pure]
abs_charges_pure = abs_charges_pure[order_pure]

#DOING THE SAME FOR r = 0.06
r = 0.06 #reflection coefficient of interfaces

eigenvalues_list = []
eigenstates_list = []

#Sweeping over phase differences
for p in tqdm(phi_values, desc="Computing eigenvalues for r=0.06 over phi values"):
    # Recreating the Hamiltonian with the updated phi
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, p, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize(k=12)

    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    #remove negative eigenvalue states
    which = eigenvalues >= 0
    eigenvalues = eigenvalues[which]
    eigenstates = eigenstates[:, which]

    #adding the ordered eigenvalues and eigenstates to lists
    eigenvalues_list.append(eigenvalues)
    eigenstates_list.append(eigenstates)

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#finding spin expectation values
spins_impure = []
for states in eigenstates_array:
    spin_at_phi = []
    for state in states.T:
        spin = spin_expectation(state)
        spin_at_phi.append(spin)
    spins_impure.append(spin_at_phi)
spins = np.array(spins_impure)

#finding charge expectation values
charges_impure = []
for states in eigenstates_array:
    charges_at_phi = []
    for state in states.T:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_impure.append(charges_at_phi)
charges = np.array(charges_impure)

#Tracking eigenstates
track_eigenstates(eigenstates_array, extra_lists=[eigenvalues_array, spins, charges])

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_impure = []
abs_eigenstates_impure = []
abs_spins_impure = []
abs_charges_impure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if np.all(eigenvalues_array[:, i] >= 0) & (np.all(eigenvalues_array[:, i] < Delta+1e-4)):
        abs_eigenvals_impure.append(eigenvalues_array[:, i])
        abs_eigenstates_impure.append(eigenstates_array[:, :, i])
        abs_spins_impure.append(spins[:, i])
        abs_charges_impure.append(charges[:, i])

abs_eigenvals_impure = np.array(abs_eigenvals_impure)
abs_eigenstates_impure = np.array(abs_eigenstates_impure)
abs_spins_impure = np.array(abs_spins_impure)
abs_charges_impure = np.array(abs_charges_impure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_impure = np.argsort(np.mean(abs_eigenvals_impure, axis=1))
abs_eigenvals_impure = abs_eigenvals_impure[order_impure]
abs_eigenstates_impure = abs_eigenstates_impure[order_impure]
abs_spins_impure = abs_spins_impure[order_impure]
abs_charges_impure = abs_charges_impure[order_impure]

print("Number of ABS states for r=0.00:", len(abs_eigenvals_pure))
print("Number of ABS states for r=0.06:", len(abs_eigenvals_impure))
print("Finished computing eigenvalues and expectation values for both r=0.00 and r=0.06.")
#%%
#Rearranging the states for r=0.06 to match r=0.00
# Reverse the reordering to restore the original array order.
reordering = [0, 1, 2, 3, 5, 4]
abs_eigenvals_impure = abs_eigenvals_impure[reordering]
abs_eigenstates_impure = abs_eigenstates_impure[reordering]
abs_spins_impure = abs_spins_impure[reordering]
abs_charges_impure = abs_charges_impure[reordering]
#%%
#Plotting the eigenvalues as a function of phi, reproducing fig 2 in the paper

fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i, energy in enumerate(abs_eigenvals_pure):
    ax.plot(phi_values, energy, linestyle='--', color=colors[i])
for i, energy in enumerate(abs_eigenvals_impure):
    ax.plot(phi_values, energy, linestyle='-', color=colors[i])
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$E$')
ax.set_yticks([0, Delta], labels=[r'$0$', r'$\Delta$'])
ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi], labels=[r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlim(-np.pi, np.pi)
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_spectrum_phi_variation.pdf", format='pdf')
plt.show()

# Plotting the spin in z
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_spins_pure)-2):
    ax.plot(phi_values, abs_spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_spins_impure)-2):
    ax.plot(phi_values, abs_spins_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$S_z$')
ax.set_yticks([-1, 0, 1], labels=[r'$-\hbar/2$', r'$0$', r'$\hbar/2$'])
ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi], labels=[r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlim(-np.pi, np.pi)
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_spins_phi_variation.pdf", format='pdf')
plt.show()

#Plotting the charge over phi
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_charges_pure)-2):
    ax.plot(phi_values, abs_charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_charges_impure)-2):
    ax.plot(phi_values, abs_charges_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$Q\,[e]$')
ax.set_yticks([-0.4, 0, 0.4], labels=[r'$-0.4$', r'$0$', r'$0.4$'])
ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi], labels=[r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlim(-np.pi, np.pi)
#set coordinate of y label
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_charges_phi_variation.pdf", format='pdf')
plt.show()

#Legend
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color=colors[c]) for c in range(6)]
handles += [Line2D([0], [0], color='k'), Line2D([0], [0], color='k', linestyle='--')]
labels = [r'$E_1$', r'$E_2$', r'$E_3$', r'$E_4$', r'$E_5$', r'$E_6$', r'$r=0.06$', r'$r=0$']
fig.legend(handles, labels, loc='center', ncol=8, frameon=False, handlelength=1.5, columnspacing=0.8)
plt.savefig('./plots/ABS_phi_legend.pdf', format='pdf', bbox_inches='tight')
plt.show()

#%%
'''
Variation of mu to reproduce fig 3 in the paper with phi=0.
'''
t = 1.0                 #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu_prime = 1e-2*t       #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 1000                #Number of sites for left and right
L = 200                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength
Bz = 0.0                #Zeeman field
phi = 0.0               #Phase difference between s.c. leads

mu_values = np.linspace(-2.005, -1.98, 500) #mu values to sweep over

eigenvalues_list = []
eigenstates_list = []
#Sweeping over mu values
for mu_val in tqdm(mu_values, desc="Computing eigenvalues for varying mu"):
    # Recreating the Hamiltonian with the updated mu
    H = Hamiltonian(t, alpha, mu_val, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize(k=12, tol=1e-15, maxiter=100000) #only need the 12 lowest eigenvalues
    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    #discard all states with negative eigenvalues, since we only want the positive ABS states
    keep_indices = np.where(eigenvalues > 0)[0]

    #adding the ordered eigenvalues and eigenstates to lists
    eigenvalues_list.append(eigenvalues[keep_indices])
    eigenstates_list.append(eigenstates[:, keep_indices])

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#Tracking eigenstates
#track_eigenstates(eigenstates_array, extra_lists=[eigenvalues_array])

pairs = []
#Going through eigenstates for each mu value and finding the degenerate pairs
for i in range(eigenvalues_array.shape[1]):
    for j in range(i+1, eigenvalues_array.shape[1]):
        #checking if the eigenvalues are degenerate
        if np.allclose(eigenvalues_array[:, i], eigenvalues_array[:, j], atol=1e-5):
            pairs.append((i, j))
            print(f"Eigenvalues {i} and {j} are degenerate for all mu values.")
            #check if eigenstates are orthogonal

Sigmaz = sp.sparse.kron(
        sp.sparse.eye(N),
        sp.sparse.csr_matrix(sigmaz @ tauz)
    )#spin expectation value over N

spins = np.zeros((eigenstates_array.shape[0], len(pairs)*2), dtype=float) #preallocating array for spins
for i, j in pairs:
    #looping over mu values
    for k in range(eigenstates_array.shape[0]):
        psi = eigenstates_array[k, :, [i, j]] #picking out the degenerate eigenstates

        G = psi @ psi.conj().T #2x2 matrix overlap matrix Gram matrix

        G_vals, G_vecs = np.linalg.eigh(G) #diagonalizing the Gram matrix

        G_inv_sqrt = G_vecs @ np.diag(1.0/np.sqrt(G_vals)) @ G_vecs.conj().T #inverse square root of the Gram matrix

        psi_ortho = G_inv_sqrt @ psi #orthonormalized degenerate eigenstates

        projected_Sz = psi_ortho @ Sigmaz @ psi_ortho.conj().T #2x2 matrix elements of spin operator in subspace

        sz_values = np.linalg.eigvalsh(projected_Sz) #two eigenvalues +- spin

        spins[k, i] = sz_values[0]
        spins[k, j] = sz_values[1]

#finding charge expectation values
charges_pure = []
for states in eigenstates_array:
    charges_at_phi = []
    for state in states.T:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_pure.append(charges_at_phi)
charges = np.array(charges_pure)

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_pure = []
abs_eigenstates_pure = []
abs_spins_pure = []
abs_charges_pure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if True: #TODO: keep all for now!
        abs_eigenvals_pure.append(eigenvalues_array[:, i])
        abs_eigenstates_pure.append(eigenstates_array[:, :, i])
        abs_spins_pure.append(spins[:, i])
        abs_charges_pure.append(charges[:, i])

#sort the eigenvals and eigenstates by size of eigenvals
abs_eigenvals_pure = np.array(abs_eigenvals_pure)
abs_eigenstates_pure = np.array(abs_eigenstates_pure)
abs_spins_pure = np.array(abs_spins_pure)
abs_charges_pure = np.array(abs_charges_pure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_pure = np.argsort(np.mean(abs_eigenvals_pure, axis=1))
abs_eigenvals_pure = abs_eigenvals_pure[order_pure]
abs_eigenstates_pure = abs_eigenstates_pure[order_pure]
abs_spins_pure = abs_spins_pure[order_pure]
abs_charges_pure = abs_charges_pure[order_pure]

#doing the same for r=0.06
r = 0.06

eigenvalues_list = []
eigenstates_list = []
#Sweeping over mu values
for mu_val in tqdm(mu_values, desc="Computing eigenvalues for varying mu"):
    # Recreating the Hamiltonian with the updated mu
    H = Hamiltonian(t, alpha, mu_val, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize(k=12, tol=1e-15, maxiter=100000) #only need the 12 lowest eigenvalues
    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    #discard all states with negative eigenvalues, since we only want the positive ABS states
    keep_indices = np.where(eigenvalues > 0)[0]

    #adding the ordered eigenvalues and eigenstates to lists
    eigenvalues_list.append(eigenvalues[keep_indices])
    eigenstates_list.append(eigenstates[:, keep_indices])

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

pairs = []
#Going through eigenstates for each mu value and finding the degenerate pairs
for i in range(eigenvalues_array.shape[1]):
    for j in range(i+1, eigenvalues_array.shape[1]):
        #checking if the eigenvalues are degenerate
        if np.allclose(eigenvalues_array[:, i], eigenvalues_array[:, j], atol=1e-5):
            pairs.append((i, j))
            print(f"Eigenvalues {i} and {j} are degenerate for all mu values.")

Sigmaz = sp.sparse.kron(
        sp.sparse.eye(N),
        sp.sparse.csr_matrix(sigmaz @ tauz)
    )#spin expectation value over N

spins = np.zeros((eigenstates_array.shape[0], len(pairs)*2), dtype=float) #preallocating array for spins
for i, j in pairs:
    #looping over mu values
    for k in range(eigenstates_array.shape[0]):
        psi = eigenstates_array[k, :, [i, j]] #picking out the degenerate eigenstates

        G = psi @ psi.conj().T #2x2 matrix overlap matrix Gram matrix

        G_vals, G_vecs = np.linalg.eigh(G) #diagonalizing the Gram matrix

        G_inv_sqrt = G_vecs @ np.diag(1.0/np.sqrt(G_vals)) @ G_vecs.conj().T #inverse square root of the Gram matrix

        psi_ortho = G_inv_sqrt @ psi #orthonormalized degenerate eigenstates

        projected_Sz = psi_ortho @ Sigmaz @ psi_ortho.conj().T #2x2 matrix elements of spin operator in subspace

        sz_values = np.linalg.eigvalsh(projected_Sz) #two eigenvalues +- spin

        spins[k, i] = sz_values[0]
        spins[k, j] = sz_values[1]

#finding charge expectation values
charges_impure = []
for states in eigenstates_array:
    charges_at_phi = []
    for state in states.T:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_impure.append(charges_at_phi)
charges = np.array(charges_impure)

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_impure = []
abs_eigenstates_impure = []
abs_spins_impure = []
abs_charges_impure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if True: #TODO: keep all for now!
        abs_eigenvals_impure.append(eigenvalues_array[:, i])
        abs_eigenstates_impure.append(eigenstates_array[:, :, i])
        abs_spins_impure.append(spins[:, i])
        abs_charges_impure.append(charges[:, i])

#sort the eigenvals and eigenstates by size of eigenvals
abs_eigenvals_impure = np.array(abs_eigenvals_impure)
abs_eigenstates_impure = np.array(abs_eigenstates_impure)
abs_spins_impure = np.array(abs_spins_impure)
abs_charges_impure = np.array(abs_charges_impure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_impure = np.argsort(np.mean(abs_eigenvals_impure, axis=1))
abs_eigenvals_impure = abs_eigenvals_impure[order_impure]
abs_eigenstates_impure = abs_eigenstates_impure[order_impure]
abs_spins_impure = abs_spins_impure[order_impure]
abs_charges_impure = abs_charges_impure[order_impure]

#%%
#plotting energies, spins and charge

#plotting with deviation from mu=-2.00
deviations_value = mu_values + 2.0

#energies
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_eigenvals_pure)):
    ax.plot(deviations_value, abs_eigenvals_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_eigenvals_impure)):
    ax.plot(deviations_value, abs_eigenvals_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$\delta \mu$')
ax.set_ylabel(r'$E$')
ax.set_yticks([0, Delta], labels=[r'$0$', r'$\Delta$'])
ax.set_xlim(deviations_value[0], deviations_value[-1])
ax.set_xticks([deviations_value[0], 0, deviations_value[-1]], labels=[r'$-\mu_1$', r'$0$', r'$\mu_2$'])
ax.axvline(0.01, color='k', alpha=0.5, linestyle='--')
ax.invert_xaxis()
ax.grid()
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_spectrum_mu_variation.pdf", format='pdf')
plt.show()

#spins
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_spins_pure)-2):
    ax.plot(deviations_value, abs_spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_spins_impure)-2):
    ax.plot(deviations_value, abs_spins_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$\delta \mu$')
ax.set_ylabel(r'$S_z$')
ax.axvline(0.01, color='k', alpha=0.5, linestyle='--')
ax.set_yticks([-1, 0, 1], labels=[r'$-\hbar/2$', r'$0$', r'$\hbar/2$'])
ax.set_xticks([deviations_value[0], 0, deviations_value[-1]], labels=[r'$-\mu_1$', r'$0$', r'$\mu_2$'])
ax.set_xlim(deviations_value[0], deviations_value[-1])
ax.set_ylim(-1.2, 1.2)
ax.invert_xaxis()
ax.grid()
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_spin_mu_variation.pdf", format='pdf')
plt.show()

#charges
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_charges_pure)-2):
    ax.plot(deviations_value, abs_charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_charges_impure)-2):
    ax.plot(deviations_value, abs_charges_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$\delta \mu$')
ax.set_ylabel(r'$Q$')
ax.axvline(0.01, color='k', alpha=0.5, linestyle='--')
ax.set_yticks([-1, 0, 1], labels=[r'$-e$', r'$0$', r'$e$'])
ax.set_xticks([deviations_value[0], 0, deviations_value[-1]], labels=[r'$-\mu_1$', r'$0$', r'$\mu_2$'])
ax.set_ylim(-1.3, 1.3)
ax.set_xlim(deviations_value[0], deviations_value[-1])
ax.invert_xaxis()
ax.grid()
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_charge_mu_variation.pdf", format='pdf')
plt.show()
#%%
#Legend
from matplotlib.legend_handler import HandlerTuple
fig = plt.figure(figsize=(5.9, 0.25))
handles = [(Line2D([0], [0], color=colors[0]), Line2D([0], [0], color=colors[1])),
           (Line2D([0], [0], color=colors[2]), Line2D([0], [0], color=colors[3])),
           (Line2D([0], [0], color=colors[4]), Line2D([0], [0], color=colors[5])),
           Line2D([0], [0], color='k'), Line2D([0], [0], color='k', linestyle='--')]
labels = [r'$E_1, E_2$', r'$E_3, E_4$', r'$E_5, E_6$', r'$r=0.06$', r'$r=0$']
fig.legend(handles, labels, loc='center', ncol=5, frameon=False, handlelength=3, columnspacing=1.5,
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
plt.savefig('./plots/ABS_mu_legend.pdf', format='pdf', bbox_inches='tight')
plt.show()

#%%
'''
Reproducing fig 4. of the paper varying B_z.
'''
t = 1.0                 #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -1.99              #Chemical potential 
mu_prime = 1e-2*t       #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 1000                #Number of sites for left and right
L = 200                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength
phi = 0.0

B_values = np.linspace(-Delta/10, Delta/10, 100) #Bz values to sweep

eigenvalues_list = []
eigenstates_list = []
#Sweeping over Bz values
for Bz_val in tqdm(B_values, desc="Computing eigenvalues for varying Bz"):
    # Recreating the Hamiltonian with the updated Bz
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz_val, r, M, L, phi, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize(k=20, tol=1e-15, maxiter=100000) #only need the 12 lowest eigenvalues
    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    #discard all states with negative eigenvalues, since we only want the positive ABS states
    keep_indices = np.where(eigenvalues > 0)[0]

    #adding the ordered eigenvalues and eigenstates to lists
    eigenvalues_list.append(eigenvalues[keep_indices])
    eigenstates_list.append(eigenstates[:, keep_indices])

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#finding spin expectation values
spins_pure = []
for states in eigenstates_array:
    spin_at_phi = []
    for state in states.T:
        spin = spin_expectation(state)
        spin_at_phi.append(spin)
    spins_pure.append(spin_at_phi)
spins = np.array(spins_pure)

#finding charge expectation values
charges_pure = []
for states in eigenstates_array:
    charges_at_phi = []
    for state in states.T:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_pure.append(charges_at_phi)
charges = np.array(charges_pure)

#Tracking eigenstates
#track_eigenstates(eigenstates_array, extra_lists=[eigenvalues_array, spins, charges])

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_pure = []
abs_eigenstates_pure = []
abs_spins_pure = []
abs_charges_pure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if True: #TODO: keep all for now!
        abs_eigenvals_pure.append(eigenvalues_array[:, i])
        abs_eigenstates_pure.append(eigenstates_array[:, :, i])
        abs_spins_pure.append(spins[:, i])
        abs_charges_pure.append(charges[:, i])

#sort the eigenvals and eigenstates by size of eigenvals
abs_eigenvals_pure = np.array(abs_eigenvals_pure)
abs_eigenstates_pure = np.array(abs_eigenstates_pure)
abs_spins_pure = np.array(abs_spins_pure)
abs_charges_pure = np.array(abs_charges_pure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_pure = np.argsort(np.mean(abs_eigenvals_pure, axis=1))
abs_eigenvals_pure = abs_eigenvals_pure[order_pure]
abs_eigenstates_pure = abs_eigenstates_pure[order_pure]
abs_spins_pure = abs_spins_pure[order_pure]
abs_charges_pure = abs_charges_pure[order_pure]

#doing the same for r=0.06
r = 0.06

eigenvalues_list = []
eigenstates_list = []
#Sweeping over Bz values
for Bz_val in tqdm(B_values, desc="Computing eigenvalues for varying Bz"):
    # Recreating the Hamiltonian with the updated Bz
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz_val, r, M, L, phi, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize(k=20, tol=1e-15, maxiter=100000) #only need the 12 lowest eigenvalues
    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    #discard all states with negative eigenvalues, since we only want the positive ABS states
    keep_indices = np.where(eigenvalues > 0)[0]

    #adding the ordered eigenvalues and eigenstates to lists
    eigenvalues_list.append(eigenvalues[keep_indices])
    eigenstates_list.append(eigenstates[:, keep_indices])

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#finding spin expectation values
spins_impure = []
for states in eigenstates_array:
    spin_at_phi = []
    for state in states.T:
        spin = spin_expectation(state)
        spin_at_phi.append(spin)
    spins_impure.append(spin_at_phi)
spins = np.array(spins_impure)

#finding charge expectation values
charges_impure = []
for states in eigenstates_array:
    charges_at_phi = []
    for state in states.T:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_impure.append(charges_at_phi)
charges = np.array(charges_impure)

#Tracking eigenstates
#track_eigenstates(eigenstates_array, extra_lists=[eigenvalues_array, spins, charges])

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_impure = []
abs_eigenstates_impure = []
abs_spins_impure = []
abs_charges_impure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if True: #TODO: keep all for now!
        abs_eigenvals_impure.append(eigenvalues_array[:, i])
        abs_eigenstates_impure.append(eigenstates_array[:, :, i])
        abs_spins_impure.append(spins[:, i])
        abs_charges_impure.append(charges[:, i])

#sort the eigenvals and eigenstates by size of eigenvals
abs_eigenvals_impure = np.array(abs_eigenvals_impure)
abs_eigenstates_impure = np.array(abs_eigenstates_impure)
abs_spins_impure = np.array(abs_spins_impure)
abs_charges_impure = np.array(abs_charges_impure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_impure = np.argsort(np.mean(abs_eigenvals_impure, axis=1))
abs_eigenvals_impure = abs_eigenvals_impure[order_impure]
abs_eigenstates_impure = abs_eigenstates_impure[order_impure]
abs_spins_impure = abs_spins_impure[order_impure]
abs_charges_impure = abs_charges_impure[order_impure]

#%%
#plotting energies, spins and charge

#energies
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_eigenvals_pure)):
    ax.plot(B_values, abs_eigenvals_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_eigenvals_impure)):
    ax.plot(B_values, abs_eigenvals_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$B_z$')
ax.set_ylabel(r'$E$')
ax.set_ylim(0, Delta+1e-4)
ax.set_xlim(-Delta/10, Delta/10)
ax.set_xticks([-Delta/10, 0, Delta/10], labels=[r'$-\Delta/10$', r'$0$', r'$\Delta/10$'])
ax.grid()
ax.set_yticks([0, Delta], labels=[r'$0$', r'$\Delta$'])
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_spectrum_Bz_variation.pdf", format='pdf')
plt.show()

#spins
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_spins_pure)-6):
    ax.plot(B_values, abs_spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_spins_impure)-6):
    ax.plot(B_values, abs_spins_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$B_z$')
ax.set_ylabel(r'$S_z$')
ax.set_ylim(-1.1, 1.1)
ax.set_xlim(-Delta/10, Delta/10)
ax.set_xticks([-Delta/10, 0, Delta/10], labels=[r'$-\Delta/10$', r'$0$', r'$\Delta/10$'])
ax.grid()
ax.yaxis.set_label_coords(-0.075, 0.5)
ax.set_yticks([-1, 0, 1], labels=[r'$-\hbar/2$', r'$0$', r'$\hbar/2$'])
plt.savefig("./plots/ABS_spin_Bz_variation.pdf", format='pdf')
plt.show()

#charges
fig, ax = plt.subplots(figsize=(2.9, 1.93))
fig.subplots_adjust(left=0.4/2.9, right=1-0.2/2.9, top=1-0.08/1.93, bottom=0.42/1.93)
for i in range(len(abs_charges_pure)-6):
    ax.plot(B_values, abs_charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_charges_impure)-6):
    ax.plot(B_values, abs_charges_impure[i], linestyle='-', color=colors[i])
ax.set_xlabel(r'$B_z$')
ax.set_ylabel(r'$Q\,[e]$')
ax.set_ylim(-0.5, 0.5)
ax.set_xlim(-Delta/10, Delta/10)
ax.set_xticks([-Delta/10, 0, Delta/10], labels=[r'$-\Delta/10$', r'$0$', r'$\Delta/10$'])
ax.grid()
ax.set_yticks([-0.4, 0, 0.4], labels=[r'$-0.4$', r'$0$', r'$0.4$'])
ax.yaxis.set_label_coords(-0.075, 0.5)
plt.savefig("./plots/ABS_charge_Bz_variation.pdf", format='pdf')
plt.show()

#legend
N = 10  # number of levels plotted in (a)
fig = plt.figure(figsize=(5.9, 0.25))
handles = [(Line2D([0], [0], color=colors[0]), Line2D([0], [0], color=colors[1])),
           (Line2D([0], [0], color=colors[2]), Line2D([0], [0], color=colors[3])),
           tuple(Line2D([0], [0], color=colors[c]) for c in range(4, N)),
           Line2D([0], [0], color='k'), Line2D([0], [0], color='k', linestyle='--')]
labels = [r'$E_1, E_2$', r'$E_3, E_4$', r'$E_{n\geq 5}$', r'$r=0.06$', r'$r=0$']
fig.legend(handles, labels, loc='center', ncol=5, frameon=False, handlelength=3, columnspacing=1.5,
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
plt.savefig('./plots/ABS_Bz_legend.pdf', format='pdf', bbox_inches='tight')
plt.show()
# %%
