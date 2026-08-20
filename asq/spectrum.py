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
import matplotlib.pyplot as plt
from tqdm import tqdm
from asq.asq import Hamiltonian, track_eigenstates, spin_expectation, charge_expectation #importing the needed functions from asq.py

#Styling preferences
plt.rcParams.update(
    {
        "font.size": 14,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,  
        "text.usetex": True,
        "xtick.top": True,
        "xtick.bottom": True,
        "xtick.direction": "in",
        "ytick.direction": "in",     
        "lines.linewidth": 2,
    }   
)

colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:brown', 'tab:pink']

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
Reproducing Fig 2 in the paper. First r=0.00 and then r=0.03.
'''
#Defining parameters as fig 2 in the paper for reproducing
t = 1.0                 #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -2.01  #Chemical potential Here different from printed paper to work
mu_prime = 1e-2*t       #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 1000                #Number of sites for left and right
L = 300                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength
Bz = 0.0                #Zeeman field

phi_values = np.linspace(-np.pi, np.pi, 100) #phi values to sweep over

eigenvalues_list = []
eigenstates_list = []

#Sweeping over phase differences
for p in tqdm(phi_values, desc="Computing eigenvalues for r=0.00 over phi values"):
    # Recreating the Hamiltonian with the updated phi
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, p, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize()

    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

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
    if np.all(eigenvalues_array[:, i] >= 0) & (np.all(eigenvalues_array[:, i] < Delta)):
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

#DOING THE SAME FOR r = 0.03
r = 0.03 #reflection coefficient of interfaces

eigenvalues_list = []
eigenstates_list = []

#Sweeping over phase differences
for p in tqdm(phi_values, desc="Computing eigenvalues for r=0.03 over phi values"):
    # Recreating the Hamiltonian with the updated phi
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, p, Delta)

    # Diagonalizing with a sparse eigensolver
    eigenvalues, eigenstates = H.diagonalize()

    order = np.argsort(eigenvalues) # ordering in size of eigenvalues

    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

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
    if np.all(eigenvalues_array[:, i] >= 0) & (np.all(eigenvalues_array[:, i] < Delta)):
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
print("Number of ABS states for r=0.03:", len(abs_eigenvals_impure))
print("Finished computing eigenvalues and expectation values for both r=0.00 and r=0.03.")
#%%
#Plotting the eigenvalues as a function of phi, reproducing fig 2 in the paper

plt.figure(figsize=(10, 6))
for i, energy in enumerate(abs_eigenvals_pure):
    plt.plot(phi_values, energy, linestyle='--', color=colors[i])
for i, energy in enumerate(abs_eigenvals_impure):
    plt.plot(phi_values, energy, linestyle='-', color=colors[i])
plt.xlabel(r'$\phi$')
plt.ylabel(r'$E$')
plt.grid()
plt.show()

# Plotting the spin in z
plt.figure(figsize=(10, 6))
for i in range(len(abs_spins_pure)-2):
    plt.plot(phi_values, abs_spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_spins_impure)-2):
    plt.plot(phi_values, abs_spins_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\phi$')
plt.ylabel(r'$S_z$')
plt.ylim(-1, 1)
plt.grid()
plt.show()

#Plotting the charge over phi
plt.figure(figsize=(10, 6))
for i in range(len(abs_charges_pure)-2):
    plt.plot(phi_values, abs_charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_charges_impure)-2):
    plt.plot(phi_values, abs_charges_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\phi$')
plt.ylabel(r'$Q$')
plt.ylim(-0.4, 0.4)
plt.grid()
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
L = 300                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength
Bz = 0.0                #Zeeman field
phi = 0.0               #Phase difference between s.c. leads

mu_values = np.linspace(-2.025, -2.00, 500) #mu values to sweep over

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
        if np.allclose(eigenvalues_array[:, i], eigenvalues_array[:, j], atol=1e-10):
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

#doing the same for r=0.03
r = 0.03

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
        if np.allclose(eigenvalues_array[:, i], eigenvalues_array[:, j], atol=1e-10):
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

#energies
plt.figure(figsize=(10, 6))
for i in range(len(abs_eigenvals_pure)):
    plt.plot(mu_values, abs_eigenvals_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_eigenvals_impure)):
    plt.plot(mu_values, abs_eigenvals_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\mu$')
plt.ylabel(r'$E$')
plt.ylim(0, 0.0020)
plt.xlim(-2.025, -2.00)
plt.gca().invert_xaxis()
plt.grid()
plt.plot()

#spins
plt.figure(figsize=(10, 6))
for i in range(len(abs_spins_pure)-2):
    plt.plot(mu_values, abs_spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_spins_impure)-2):
    plt.plot(mu_values, abs_spins_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\mu$')
plt.ylabel(r'$S_z$')
plt.ylim(-1.25, 1.25)
plt.xlim(-2.025, -2.00)
plt.gca().invert_xaxis()
plt.grid()
plt.plot()

#charges
plt.figure(figsize=(10, 6))
for i in range(len(abs_charges_pure)-2):
    plt.plot(mu_values, abs_charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_charges_impure)-2):
    plt.plot(mu_values, abs_charges_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\mu$')
plt.ylabel(r'$Q$')
plt.ylim(-1, 1)
plt.xlim(-2.025, -2.00)
plt.gca().invert_xaxis()
plt.grid()
plt.show()
#%%
'''
Reproducing fig 4. of the paper varying B_z.
'''
t = 1.0                 #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -2.01              #Chemical potential 
mu_prime = 1e-2*t       #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 1000                #Number of sites for left and right
L = 300                 #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3*t          #Pairing strength

B_values = np.linspace(-Delta/10, Delta/10, 100) #Bz values to sweep

eigenvalues_list = []
eigenstates_list = []
#Sweeping over Bz values
for Bz_val in tqdm(B_values, desc="Computing eigenvalues for varying Bz"):
    # Recreating the Hamiltonian with the updated Bz
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz_val, r, M, L, phi, Delta)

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

#doing the same for r=0.03
r = 0.03

eigenvalues_list = []
eigenstates_list = []
#Sweeping over Bz values
for Bz_val in tqdm(B_values, desc="Computing eigenvalues for varying Bz"):
    # Recreating the Hamiltonian with the updated Bz
    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz_val, r, M, L, phi, Delta)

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
plt.figure(figsize=(10, 6))
for i in range(len(abs_eigenvals_pure)):
    plt.plot(B_values, abs_eigenvals_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_eigenvals_impure)):
    plt.plot(B_values, abs_eigenvals_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$B_z$')
plt.ylabel(r'$E$')
plt.grid()
plt.plot()

#spins
plt.figure(figsize=(10, 6))
for i in range(len(abs_spins_pure)-2):
    plt.plot(B_values, abs_spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_spins_impure)-2):
    plt.plot(B_values, abs_spins_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$B_z$')
plt.ylabel(r'$S_z$')
plt.grid()
plt.plot()

#charges
plt.figure(figsize=(10, 6))
for i in range(len(abs_charges_pure)-2):
    plt.plot(B_values, abs_charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(abs_charges_impure)-2):
    plt.plot(B_values, abs_charges_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$B_z$')
plt.ylabel(r'$Q$')
plt.ylim(-0.25, 0.25)
plt.grid()
plt.show()