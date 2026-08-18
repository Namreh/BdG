'''
---------------------------------------------------------------------------------------------------------------------------------------
Implementation of the BdG Hamiltonian and reproduction of results found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
#Importing libraries
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import sys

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

#DEFINING HELPING FUNCTIONS
def spin_expectation(state):
    '''
    Function to calculate the expectation value of the spin operator in z.
    
    Parameters:
        state (np.ndarray): The state vector. Should have shape 8*N.
    Returns:
        float: The expectation value of the spin operator in z.
    '''
    Sigmaz = sp.sparse.kron(
        sp.sparse.eye(len(state)//8),
        sp.sparse.csr_matrix(sigmaz @ tauz)
    )
    return np.real(np.vdot(state, Sigmaz@state))

def charge_expectation(state):
    '''
    Function to calculate the expectation value of the charge operator.
    
    Parameters:
        state (np.ndarray): The state vector. Should have shape 8*N.
    Returns:
        float: The expectation value of the charge operator.
    '''
    Tauz = sp.sparse.kron(
        sp.sparse.eye(len(state)//8),
        sp.sparse.csr_matrix(tauz)
    )
    return -np.real(np.vdot(state, Tauz@state))



class Hamiltonian:
    '''
    Class that implements the Hamiltonian of the system described in DOI: 10.1103/PhysRevB.106.014501.
    '''
    def __init__(self, t, alpha, mu, mu_prime, alpha_prime, Bz, r, M, L, phi, Delta, Delta_i=None, phi_i=None, t_i=None):
        #defining the parameters of the Hamiltonian
        self.t = t
        self.alpha = alpha
        self.mu = mu
        self.mu_prime = mu_prime
        self.alpha_prime = alpha_prime
        self.Bz = Bz
        self.r = r
        self.M = M
        self.L = L
        self.N = 2*M + L
        self.phi = phi
        self.Delta = Delta

        # If custom functions are provided overwrite the default methods
        if Delta_i is not None:
            self.Delta_i = Delta_i
        if phi_i is not None:
            self.phi_i = phi_i
        if t_i is not None:
            self.t_i = t_i

        #creates the Hamiltonian matrix
        self.H = self.create_hamiltonian()

    def t_i(self, i):
        return self.t * (1 - self.r * (int(i == self.M-1) + int(i == self.M+self.L-1))) #explains decreased reflectivity at interfaces

    def Delta_i(self, i):
        if self.M <= i < self.M + self.L:
            return 0.0
        return self.Delta

    def phi_i(self, i):
        if i < self.M:
            return -self.phi/2
        elif i < self.M + self.L:
            return 0.0
        else:
            return +self.phi/2

    def off_diag_block(self, i):
        '''
        Function to construct off-diagonal 8x8 blocks
        This returns the upper diagonal, while conjugate gives the lower diagonal.
        
        Parameters:
            i (int): The site index.
        Returns:
            np.ndarray: The upper diagonal 8x8 block for site i and i+1.
        '''
        return self.t_i(i)*tauz + 1j*self.alpha*sigmaz

    def diag_block(self, i):
        '''
        Function to construct diagonal 8x8 blocks
        
        Parameters:
            i (int): The site index.
        Returns:
            np.ndarray: The diagonal 8x8 block for site i.
        '''
        return self.mu*tauz+self.mu_prime*subband_select@tauz + self.Delta_i(i)*np.cos(self.phi_i(i))*sigmay@tauy + self.Delta_i(i)*np.sin(self.phi_i(i))*sigmay@taux + self.alpha_prime*sigmay@rhoy@tauz + self.Bz*sigmaz@tauz 

    def diagonalize(self, k=40, sigma=0.0, which='LM', tol=1e-12, maxiter=50000):
        '''
        Function to diagonalize the Hamiltonian. Uses a sparse eigensolver to find k smallest eigenvalues
        
        Parameters:
            k (int): Number of eigenvalues to compute. Default is 40.
            sigma (float): Shift for the eigensolver. Default is 0.0.
            which (string): Which k eigenvalues to find. Default is 'LM' (largest magnitude).
            tol (float): Tolerance for convergence. Default is 1e-12.
            maxiter (int): Maximum number of iterations. Default is 50000.
        Returns:
            tuple: A tuple containing the eigenvalues and eigenvectors.
        '''
        return sp.sparse.linalg.eigsh(self.H, k=k, sigma=sigma, which=which, tol=tol, maxiter=maxiter)

    def create_hamiltonian(self):
        '''
        Function to construct the full check Hamiltonian.

        Returns:
            sp.sparse.csr_matrix: The full Hamiltonian matrix 8x8 in CSR format.
        '''
        #Putting together diagonal blocks to give full Hamiltonian check H
        H = sp.sparse.lil_matrix((8*self.N, 8*self.N), dtype=complex)

        #Loop through each site to fill. TODO: See if this could be more efficient.
        for i in range(self.N):
            H[8*i:8*(i+1), 8*i:8*(i+1)] = self.diag_block(i) # Diagonal blocks
            if i > 0: 
                H[8*i:8*(i+1), 8*(i-1):8*(i)] = self.off_diag_block(i-1).conj().T # Lower diagonal blocks, to the left of diagonal
            if i < self.N-1:
                H[8*i:8*(i+1), 8*(i+1):8*(i+2)] = self.off_diag_block(i) # Upper diagonal block, to the right of diagonal      

        #convert H to csr format, saves memory and good for math
        H = H.tocsr()

        return H

#%%
'''
Reproducing Fig 2 in the paper. First r=0.00 and then r=0.03.
'''
#Defining parameters as fig 2 in the paper for reproducing
t = 1.0                 #Hopping amplitude
alpha = 1e-1*t          #Spin-orbit
alpha_prime = 1e-2*t    #Interband spin-orbit
mu = -2.01*t            #Chemical potential Here different from printed paper to work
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

#Tracking eigenstates, finds most overlap and orders them in a continuous manner TODO: this should be done more sophisticated way perhaps?
for i in range(1, len(eigenstates_list)):
    # Compute the overlap between the current and previous eigenstates
    overlap = np.abs(np.dot(eigenstates_list[i-1].conj().T, eigenstates_list[i]))

    row_ind, col_ind = linear_sum_assignment(-overlap)

    eigenvalues_list[i] = eigenvalues_list[i][col_ind]
    eigenstates_list[i] = eigenstates_list[i][:, col_ind]

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_pure = []
abs_eigenstates_pure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if np.all(eigenvalues_array[:, i] >= 0) & (np.all(eigenvalues_array[:, i] < Delta)):
        abs_eigenvals_pure.append(eigenvalues_array[:, i])
        abs_eigenstates_pure.append(eigenstates_array[:, :, i])

#sort the eigenvals and eigenstates by size of eigenvals
abs_eigenvals_pure = np.array(abs_eigenvals_pure)
abs_eigenstates_pure = np.array(abs_eigenstates_pure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_pure = np.argsort(np.mean(abs_eigenvals_pure, axis=1))
abs_eigenvals_pure = abs_eigenvals_pure[order_pure]
abs_eigenstates_pure = abs_eigenstates_pure[order_pure]

#finding spin expectation values
spins_pure = []
for states in abs_eigenstates_pure:
    spin_at_phi = []
    for state in states:
        spin = spin_expectation(state)
        spin_at_phi.append(spin)
    spins_pure.append(spin_at_phi)
spins = np.array(spins_pure)

#finding charge expectation values
charges_pure = []
for states in abs_eigenstates_pure:
    charges_at_phi = []
    for state in states:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_pure.append(charges_at_phi)
charges = np.array(charges_pure)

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

#Tracking eigenstates, finds most overlap and orders them in a continuous manner TODO: this should be done more sophisticated way perhaps?
for i in range(1, len(eigenstates_list)):
    # Compute the overlap between the current and previous eigenstates
    overlap = np.abs(np.dot(eigenstates_list[i-1].conj().T, eigenstates_list[i]))

    row_ind, col_ind = linear_sum_assignment(-overlap)

    eigenvalues_list[i] = eigenvalues_list[i][col_ind]
    eigenstates_list[i] = eigenstates_list[i][:, col_ind]

eigenvalues_array = np.array(eigenvalues_list) #converting to array
eigenstates_array = np.array(eigenstates_list) #converting to array

#picking out ABS states (only the positive ones below the gap)
abs_eigenvals_impure = []
abs_eigenstates_impure = []
#pick out the positive states below the gap
for i in range(eigenvalues_array.shape[1]):
    #checking that all values are positive
    if np.all(eigenvalues_array[:, i] >= 0) & (np.all(eigenvalues_array[:, i] < Delta)):
        abs_eigenvals_impure.append(eigenvalues_array[:, i])
        abs_eigenstates_impure.append(eigenstates_array[:, :, i])

abs_eigenvals_impure = np.array(abs_eigenvals_impure)
abs_eigenstates_impure = np.array(abs_eigenstates_impure)

#sorting the eigenvalues by mean size of eigenvalues over phi, to make the plotting more clear
order_impure = np.argsort(np.mean(abs_eigenvals_impure, axis=1))
abs_eigenvals_impure = abs_eigenvals_impure[order_impure]
abs_eigenstates_impure = abs_eigenstates_impure[order_impure]

#finding spin expectation values
spins_impure = []
for states in abs_eigenstates_impure:
    spin_at_phi = []
    for state in states:
        spin = spin_expectation(state)
        spin_at_phi.append(spin)
    spins_impure.append(spin_at_phi)
spins = np.array(spins_impure)

#finding charge expectation values
charges_impure = []
for states in abs_eigenstates_impure:
    charges_at_phi = []
    for state in states:
        charge = charge_expectation(state)
        charges_at_phi.append(charge)
    charges_impure.append(charges_at_phi)
charges = np.array(charges_impure)

print("Number of ABS states for r=0.00:", len(abs_eigenvals_impure))
print("Number of ABS states for r=0.03:", len(abs_eigenvals_pure))
print("Finished computing eigenvalues and expectation values for both r=0.00 and r=0.03.")
#%%
#Plotting the eigenvalues as a function of phi, reproducing fig 2 in the paper
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:brown', 'tab:pink']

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
for i in range(len(spins_pure)-2):
    plt.plot(phi_values, spins_pure[i], linestyle='--', color=colors[i])
for i in range(len(spins_impure)-2):
    plt.plot(phi_values, spins_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\phi$')
plt.ylabel(r'$S_z$')
plt.grid()
plt.show()

#Plotting the charge over phi
plt.figure(figsize=(10, 6))
for i in range(len(charges_pure)-2):
    plt.plot(phi_values, charges_pure[i], linestyle='--', color=colors[i])
for i in range(len(charges_impure)-2):
    plt.plot(phi_values, charges_impure[i], linestyle='-', color=colors[i])
plt.xlabel(r'$\phi$')
plt.ylabel(r'$Q$')
plt.grid()
plt.show()


#%%
'''
--------------------------------------------------------------------------------
VALIDITY TESTING OF THE BdG HAMILTONIAN IMPLEMENTATION
NO REPRODUCTION OF PAPER RESULTS, JUST TESTING THE IMPLEMENTATION BELOW HERE
--------------------------------------------------------------------------------
'''
sys.exit() #added to not run this part of the code when recreating results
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
hermiticity_check = np.allclose(H.toarray(), H.getH().toarray())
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
alpha = 1e-1            #Spin-orbit
alpha_prime = 1e-2      #Interband spin-orbit
mu = -1.9               #Chemical potential
mu_prime = 1e-2         #Second band chemical potential
Delta = 2e-3            #Pairing strength
Bz = 0.0                #Zeeman field

def Hk(k):
    return (2*t*np.cos(k)+mu)*tauz + 2*alpha*np.sin(k)*sigmaz + mu_prime*subband_select@tauz + alpha_prime*sigmay@tauz@rhoy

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

for i in [0, 1, 2, 3, 4, 5, 6, 7]:
    plt.plot(k_values, energies[:, i], label=f'Band {i+1}')
plt.axhline(0, color='k', linestyle='--')
plt.xlabel('k')
plt.ylabel('Energy')
plt.show()

#doing the same with a shifted mu
mu = -2.01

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