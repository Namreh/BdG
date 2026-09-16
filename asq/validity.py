'''
--------------------------------------------------------------------------------
VALIDITY TESTING OF THE BdG HAMILTONIAN IMPLEMENTATION
NO REPRODUCTION OF PAPER RESULTS, JUST TESTING THE IMPLEMENTATION BELOW HERE
--------------------------------------------------------------------------------
'''
#%%
#Importing libraries
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
from asq import Hamiltonian #importing the needed functions from asq.py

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
t = 1.0                 #Hopping amplitude
alpha = 1e-1            #Spin-orbit
alpha_prime = 1e-2      #Interband spin-orbit
mu = -1.8               #Chemical potential
mu_prime = 1e-2         #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 100                  #Number of sites for left and right
L = 10                   #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3            #Pairing strength
Bz = 0.0                #Zeeman field
phi = 0.0               #Phase

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta).H #getting out the matrix

#DIMENSIONALITY:
print(f"Hamiltonian should be {8*N}x{8*N}, actual shape: ", H.shape)

#HERMITICITY:
hermiticity_check = np.allclose(H.toarray(), H.getH().toarray(), rtol=1e-15)
print(f"Hamiltonian is Hermitian: {hermiticity_check}")

#PARTICLE HOLE SYMMETRY:
eigenvalues, _ = np.linalg.eigh(H.toarray())
particle_hole_symmetry_check = np.allclose(eigenvalues, -eigenvalues[::-1])
print(f"Eigenvalues exhibit particle-hole symmetry: {particle_hole_symmetry_check}")
print(f"Number of eigenvalues should be {8*N}, actual number: {len(eigenvalues)}")

#NORMAL CONDUCTOR
alpha = 0.0
alpha_prime = 0.0
Bz = 0.0
Delta = 0.0
mu_prime = 0.0
r = 0.0
phi = 0.0

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta).H #getting out the matrix

E_num = np.linalg.eigvalsh(H.toarray())
E_num = np.sort(E_num)

#Analytical solution. Here each energy appear four times due to spin and particle-hole?
m = np.arange(1, N + 1)

epsilon = mu + 2*t*np.cos(m*np.pi/(N+1)) #

# BdG spectrum: ±epsilon
E_expected = np.concatenate([epsilon, -epsilon])

# Fourfold spin/band degeneracy
E_expected = np.repeat(E_expected, 4)

E_expected = np.sort(E_expected)

error = np.max(np.abs(E_num - E_expected))

print("Maximum error between analytic and numerical solution t, mu n.e. 0:", error)

plt.figure(figsize=(8,5))

plt.plot(E_expected, 'o', label='Analytical')
plt.plot(E_num, 'x', label='Numerical')

plt.xlabel("Eigenvalue index")
plt.ylabel("Energy")
plt.legend()
plt.grid()

plt.show()

#SUPERCONDUCTOR HOMOGENOUS
Delta = 1 #homogenous pairing potential 
phi = 0.0
def Delta_i(i):#constant over whole region
    return Delta

def phi_i(i):#constant over whole region
    return 0.0

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, Delta_i = Delta_i, phi_i = phi_i).H #getting out the matrix

E_num = np.linalg.eigvalsh(H.toarray())
E_num = np.sort(E_num)

E_subgap = E_num[np.abs(E_num) < Delta]

print("Subgap energies:", E_subgap)

#GLOBAL PHASE INVARIANCE
def phi_i(i):
    return phi

phi = 0.0

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, phi_i=phi_i, Delta_i=Delta_i).H

E_num_phi0 = np.linalg.eigvalsh(H.toarray())
E_num_phi0 = np.sort(E_num_phi0)

phi = np.pi/3

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, phi_i=phi_i, Delta_i=Delta_i).H

E_num_phi_pi_over_3 = np.linalg.eigvalsh(H.toarray())
E_num_phi_pi_over_3 = np.sort(E_num_phi_pi_over_3)


phi = np.pi/2

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, phi_i=phi_i, Delta_i=Delta_i).H

E_num_phi_pi_over_2 = np.linalg.eigvalsh(H.toarray())
E_num_phi_pi_over_2 = np.sort(E_num_phi_pi_over_2)

#plot all the spectra together
plt.plot(E_num_phi_pi_over_2, 's', label='phi=pi/2')
plt.plot(E_num_phi0, 'o', label='phi=0')
plt.plot(E_num_phi_pi_over_3, 'x', label='phi=pi/3')
plt.xlabel("Eigenvalue index")
plt.ylabel("Energy")
plt.legend()
plt.grid()
plt.show()

#calculate differences numerically
E_diff_0_pi_over_3 = np.max(np.abs(E_num_phi0 - E_num_phi_pi_over_3))
E_diff_0_pi_over_2 = np.max(np.abs(E_num_phi0 - E_num_phi_pi_over_2))
E_diff_pi_over_3_pi_over_2 = np.max(np.abs(E_num_phi_pi_over_3 - E_num_phi_pi_over_2))
print("Max difference between phi=0 and phi=pi/3:", E_diff_0_pi_over_3)
print("Max difference between phi=0 and phi=pi/2:", E_diff_0_pi_over_2)
print("Max difference between phi=pi/3 and phi=pi/2:", E_diff_pi_over_3_pi_over_2)

#SUPERCONDUCTIVITY GAP CLOSING WITH SOC
t = 1.0                 #Hopping amplitude
alpha = 0            #Spin-orbit
alpha_prime = 0      #Interband spin-orbit
mu = -1.9               #Chemical potential
mu_prime = 0         #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 100                  #Number of sites for left and right
L = 10                   #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 1            #Pairing strength
Bz = 0.0                #Zeeman field

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, phi_i=phi_i, Delta_i=Delta_i).H

eigenvals_soc_off = np.linalg.eigvalsh(H.toarray())
#order the eigenvals
eigenvals_soc_off = np.sort(eigenvals_soc_off)

alpha = 0.5 #turn soc on

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, phi_i=phi_i, Delta_i=Delta_i).H

eigenvals_soc_on = np.linalg.eigvalsh(H.toarray())
#order the eigenvals
eigenvals_soc_on = np.sort(eigenvals_soc_on)

plt.plot(eigenvals_soc_on, 'o', label='alpha=0.5')
plt.plot(eigenvals_soc_off, 'x', label='alpha=0.0')
plt.legend()
plt.xlabel("Eigenvalue index")
plt.ylabel("Energy")
plt.grid()
plt.show()

#%%
#SOC WITHOUT SC
t = 1.0                 #Hopping amplitude
alpha = 1            #Spin-orbit
alpha_prime = 0      #Interband spin-orbit
mu = -1.9               #Chemical potential
mu_prime = 0         #Second band chemical potential
r = 0.00                #Reflection coefficient of interfaces
M = 100                  #Number of sites for left and right
L = 10                   #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 0.0            #Pairing strength
Bz = 0.0                #Zeeman field

H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, phi_i=phi_i, Delta_i=Delta_i).H

eigenvalues, _ = np.linalg.eigh(H.toarray())

m = np.arange(1, N + 1)

epsilon_analytical = (
    mu
    + 2*np.sqrt(t**2 + alpha**2)#renormalization
    * np.cos(m*np.pi/(N+1))
)

E_positive = epsilon_analytical
E_expected = np.concatenate([-E_positive, E_positive])

# 2 spin × 2 band degeneracy
E_expected = np.repeat(E_expected, 4)

E_expected = np.sort(E_expected)

error = np.max(np.abs(eigenvalues - E_expected))

print("Maximum eigenvalue error for s.o.c.:", error)

#%%
# ENERGY DIFFERENCE BETWEEN SUBBANDS
t = 1.0
alpha = 0.0
alpha_prime = 0.0
mu = -1.9
mu_prime = 2.0
r = 0.0
M = 100
L = 10
N = 2*M + L
Delta = 0.0
Bz = 0.0

H = Hamiltonian(
    t, alpha, mu, mu_prime, alpha_prime,
    Bz, r, M, L, phi, Delta
).H

eigenvalues = np.linalg.eigvalsh(H.toarray())
eigenvalues = np.sort(eigenvalues)


# Analytical open-chain levels
m = np.arange(1, N + 1)
k_m = m*np.pi/(N + 1)

epsilon_1 = mu + 2*t*np.cos(k_m)
epsilon_2 = mu + 2*mu_prime + 2*t*np.cos(k_m)

# BdG particle-hole partners
expected = np.concatenate([
    epsilon_1,
    epsilon_2,
    -epsilon_1,
    -epsilon_2
])

# Spin degeneracy
expected = np.repeat(expected, 2)

expected = np.sort(expected)


error = np.max(np.abs(eigenvalues - expected))

print("Hamiltonian shape:", H.shape)
print("Analytical spectrum length:", len(expected))
print("Numerical spectrum length:", len(eigenvalues))
print("Maximum error:", error)

#%%
# SUBBAND MIXING WITH INTERBAND SPIN-ORBIT
t = 1.0
alpha = 0.0
alpha_prime = 1.0
mu = -1.9
mu_prime = 0
r = 0.0
M = 100
L = 10
N = 2*M + L
Delta = 0.0
Bz = 0.0

H = Hamiltonian(
    t, alpha, mu, mu_prime, alpha_prime,
    Bz, r, M, L, phi, Delta
).H

eigenvalues = np.linalg.eigvalsh(H.toarray())
eigenvalues = np.sort(eigenvalues)

epsilon_1 = mu + 2*t*np.cos(k_m) + alpha_prime
epsilon_2 = mu + 2*t*np.cos(k_m) - alpha_prime

analytical = np.concatenate([
    epsilon_1,
    epsilon_2,
    -epsilon_1,
    -epsilon_2
])

# 2-fold degeneracy of sigma_y rho_y
analytical = np.repeat(analytical, 2)

analytical = np.sort(analytical)

error = np.max(np.abs(eigenvalues - analytical))

print("Maximum error:", error)

#%%
#Analysis of the presented f.t. Hamiltonian w.o. gap - here 8 bands, in article they present 4 of them.

#Defining parameters as fig 2 in the paper for reproducing
t = 1.0                 #Hopping amplitude
alpha = 0.057971014492753624            #Spin-orbit
alpha_prime = 0.008961702723517468      #Interband spin-orbit
mu = -2.01              #Chemical potential
mu_prime = 0.012438064777680351         #Second band chemical potential
Delta = 2e-3            #Pairing strength
Bz = 0#2e-4                #Zeeman field

def Hk(k):
    return (2*t*np.cos(k)+mu)*tauz + 2*alpha*np.sin(k)*sigmaz + mu_prime*subband_select@tauz + alpha_prime*sigmay@tauz@rhoy + Bz*sigmaz@tauz

k_values = np.linspace(-np.pi/10, np.pi/10, 5000)

energies = []
states = []
for k in k_values:
    H_k = Hk(k)
    #finding the eigenvalues of the Hamiltonian for each k and the state
    eigenvalues_k, eigenstates_k = np.linalg.eigh(H_k)
    #appending the eigenvalues to the list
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

plt.figure(figsize=(8,4))
for i in [4,5,6,7]: #plotting all 8 bands
    plt.plot(k_values, energies[:, i], label=f'Band {i+1}')
plt.axhline(0, color='k', linestyle='--')
plt.xlabel('k')
plt.ylabel('Energy')
plt.xlim(-np.pi/10, np.pi/10)
plt.ylim(-0.025, 0.1)
plt.show()

#doing the same with a shifted mu
mu = -2.032

energies_shifted = []
states_shifted = []
for k in k_values:
    H_k = Hk(k)
    #finding the eigenvalues of the Hamiltonian for each k and the state
    eigenvalues_k, eigenstates_k = np.linalg.eigh(H_k)
    #appending the eigenvalues to the list
    energies_shifted.append(eigenvalues_k)
    states_shifted.append(eigenstates_k)

energies_shifted = np.array(energies_shifted)
energies_shifted = energies_shifted.reshape(len(k_values), 8)
states_shifted = np.array(states_shifted)
states_shifted = states_shifted.reshape(len(k_values), 8, 8)

#Tracking eigenstates to make them continuous similar as before
for i in range(1, len(states_shifted)):
    overlap = np.abs(np.dot(states_shifted[i-1].conj().T, states_shifted[i]))
    row_ind, col_ind = linear_sum_assignment(-overlap)
    energies_shifted[i] = energies_shifted[i][col_ind]
    states_shifted[i] = states_shifted[i][:, col_ind]

#Reorder energies_shifted to match the ordering of energies
for i in range(len(k_values)):
    overlap = np.abs(np.dot(states[i].conj().T, states_shifted[i]))
    row_ind, col_ind = linear_sum_assignment(-overlap)
    energies_shifted[i] = energies_shifted[i][col_ind]
    states_shifted[i] = states_shifted[i][:, col_ind]

energy_difference = energies_shifted - energies
assert np.allclose(energy_difference, energy_difference[0]), "Energy difference is not constant across k values."
print("Energy difference between the two mu values is constant across k values:", energy_difference[0])
# %%
#Finding the value of mu that gives same equal spacing between bands at k = 0.0
t = 1.0                 #Hopping amplitude
alpha = 0.057971014492753624            #Spin-orbit
alpha_prime = 0.008961702723517468      #Interband spin-orbit
mu_prime = 0.012438064777680351        #Second band chemical potential
Delta = 2e-3            #Pairing strength
Bz = 0.0                #Zeeman field
k = 0.0
H0 = Hk(k)
mu_vals = np.linspace(-2.1, -1.8, 200000)
for mu_val in mu_vals:
    mu = mu_val
    H0 = Hk(k)
    eigenvalues, _ = np.linalg.eigh(H0)
    #checking if the all eight eigenvalues have same magnitude within a tolerance of 1e-4
    if np.all(np.abs(np.diff(np.sort(np.abs(eigenvalues)))) < 1e-6):
        print("Found mu value that gives equal spacing between bands at k=0:", mu_val)
        break
# %%
Cj = np.array(['cj↑1', 'cj↓1', 'cj↑2', 'cj↓2', 'c†j↑1', 'c†j↓1', 'c†j↑2', 'c†j↓2'])
Cjdag = np.array(['c†j↑1', 'c†j↓1', 'c†j↑2', 'c†j↓2', 'cj↑1', 'c j↓1', 'cj↑2', 'cj↓2'])
M = np.real_if_close(subband_select@tauz)
print(M)

terms = []
for i, left_op in enumerate(Cjdag):
    for j, right_op in enumerate(Cj):
        coeff = M[i, j]
        if np.abs(coeff) > 1e-12:
            coeff = np.real_if_close(coeff)
            terms.append(f"({coeff}) {left_op}{right_op}")

print(" + ".join(terms) if terms else "0")
# %%
#Testing effect of r=1

t = 1.0                 #Hopping amplitude
alpha = 0           #Spin-orbit
alpha_prime = 0      #Interband spin-orbit
mu = -2.01               #Chemical potential
mu_prime = 1e-2        #Second band chemical potential
r = 1                 #Reflection coefficient of interfaces
M = 100                  #Number of sites for left and right
L = 10                   #Number of sites for the link
N = 2*M + L             #Total number of sites
Delta = 2e-3            #Pairing strength
Bz = 0.0                #Zeeman field

phi_vals = np.linspace(-np.pi, np.pi, 50)

eigenvalues_list = []
for phi in phi_vals:

    H = Hamiltonian(t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta) #getting out the matrix

    eigenvalues, _ = H.diagonalize()

    #sorting the eigenvalues
    eigenvalues = np.sort(eigenvalues)
    #removing the eigenvalues that are negative the gap
    eigenvalues = eigenvalues[eigenvalues >=0]
    print(len(eigenvalues))
    eigenvalues_list.append(eigenvalues)


#plotting scatter plott of all eigenvalues at different phi values
for i, eigenvalues in enumerate(eigenvalues_list):
    for j, eigenvalue in enumerate(eigenvalues):
        plt.scatter(phi_vals[i], eigenvalue, color='tab:orange', s=10)
plt.axhline(Delta, color='tab:blue', linestyle='--')
plt.xlabel('phi')
plt.ylabel('Energy')
plt.xlim(-np.pi, np.pi)
plt.show()

#checking if the eigenvalues are constant with respect to phi
eigenvalues_array = np.array(eigenvalues_list)
eigenvalues_diff = np.max(np.abs(np.diff(eigenvalues_array, axis=0)), axis=0)
print("Maximum difference between eigenvalues at different phi values:", np.max(eigenvalues_diff))
# %%
