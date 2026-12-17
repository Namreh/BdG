'''
---------------------------------------------------------------------------------------------------------------------------------------
Implementation of the BdG Hamiltonian found in DOI: https://doi.org/10.1103/PhysRevB.111.045304.
Author: Herman Neple
---------------------------------------------------------------------------------------------------------------------------------------
'''
#%%
#Importing libraries
import numpy as np
import scipy as sp
from functools import reduce
from scipy.optimize import linear_sum_assignment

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
    return np.real(np.vdot(state, Tauz@state))

def track_eigenstates(eigenstates_list, extra_lists=None, extra_weights=None):
    '''
    Function to reorder eigenstates based on maximum overlap between consecutive eigenstates.

    Parameters:
        eigenstates_list: List of eigenstates for each parameter value. Expects on form (number of parameter values, number of eigenstates, dimension of eigenstates)
        extra_lists: List of additional lists to base reodering on and reorder along with the eigenstates. Each list should have the structure (number of parameter values, number of values). For example eigenvalues.
        extra_weights: List of weights for the extra lists. The weights decide how much the extra lists are important in tracking continuity.
    '''
    if extra_lists is None:
        extra_lists = []
    if extra_weights is None:
        extra_weights = [0.0] * len(extra_lists)
    for i in range(1, len(eigenstates_list)):
        overlap = np.abs(eigenstates_list[i-1].conj().T @ eigenstates_list[i])**2 # <psi_i-1|psi_i>

        cost_matrix = -overlap

        for j, extra_list in enumerate(extra_lists):
            scale = np.max(np.abs(extra_list[i-1][:, np.newaxis]-extra_list[i]))
            cost_matrix += extra_weights[j] * np.abs(extra_list[i-1][:, np.newaxis]-extra_list[i]) / scale

        _, col_ind = linear_sum_assignment(cost_matrix) #Hungarian algorithm maximizes state overlap globally

        #reordering the eigenstates based on the column indices from the Hungarian algorithm
        eigenstates_list[i] = eigenstates_list[i][:, col_ind]
        for extra_list in extra_lists:
            extra_list[i] = extra_list[i][col_ind]
class Hamiltonian:
    '''
    Class that implements the Hamiltonian of the system described in DOI: 10.1103/PhysRevB.106.014501.
    '''
    def __init__(self, t, alpha, mu, mu_prime, alpha_prime, By, r, M, L, phi, Delta, Delta_i=None, phi_i=None, t_i=None):
        #defining the parameters of the Hamiltonian
        self.t = t
        self.alpha = alpha
        self.mu = mu
        self.mu_prime = mu_prime
        self.alpha_prime = alpha_prime
        self.By = By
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
        return self.t * (1 - self.r * (int(i == self.M-1) + int(i == self.M+self.L-1))) #explains increased reflectivity at interfaces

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
        return -self.t_i(i)*tauz + 1j*self.alpha*sigmaz

    def diag_block(self, i):
        '''
        Function to construct diagonal 8x8 blocks
        
        Parameters:
            i (int): The site index.
        Returns:
            np.ndarray: The diagonal 8x8 block for site i.
        '''
        return -self.mu*tauz + self.mu_prime*subband_select@tauz + self.Delta_i(i)*np.cos(self.phi_i(i))*sigmay@tauy + self.Delta_i(i)*np.sin(self.phi_i(i))*sigmay@taux + self.alpha_prime*sigmax@rhoy + self.By*sigmaz@tauz 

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

class TelegraphNoise:
    '''
    Class that models telegraph noise in qubit system.
    '''
    def __init__(self, A, Dj, L, M, Nt, lf, hf, q0, q1):
        '''
        Initialize the class

        Parameters:
            A (float): Amplitude of the noise.
            Dj (8x8 matrix): The observable operator for site j.
            N (int): Total number of lattice sites.
            Nt (int): Number of fluctuators.
            lf (float): Lower frequency cutoff in Hz.
            hf (float): Upper frequency cutoff in Hz.
            q0 (np.ndarray): State vector for qubit state 0.
            q1 (np.ndarray): State vector for qubit state 1.
        '''
        self.A = A
        self.Dj = Dj
        self.Nt = Nt
        self.lf = lf
        self.hf = hf
        self.q0 = q0
        self.q1 = q1

        #Arrays to describe the fluctuators
        self.frequencies = np.array([self.get_frequency() for _ in range(Nt)])  # Random frequencies from 1/f distribution
        self.periods = 1 / self.frequencies # Periods of the fluctuators
        normal_sites = np.arange(M, M+L, dtype=int) # Normal sites in the wire
        self.sites = np.random.choice(2*M + L, size=Nt, replace=False) # Random and unique sites for fluctuators
        self.states = np.random.choice([-1, 1], size=Nt) # Random initial states for fluctuators
        self.t = np.zeros(Nt) # Initial times for each fluctuator
        self.next_times = np.random.exponential(self.periods) # Time until next flip for each fluctuator
        self.d = np.zeros(Nt, dtype=complex) # Matrix element differences for each fluctuator

        for i in range(Nt):
            j = self.sites[i]
            q0j = q0[8*j:8*(j+1)] #Extracting the 8x1 block for state 0 at site j
            q1j = q1[8*j:8*(j+1)] #Extracting the 8x1 block for state 1 at site j
            d = (q0j.conj().T @ self.Dj @ q0j - q1j.conj().T @ self.Dj @ q1j)/2 #matrix element difference
            self.d[i] = d # Store the matrix element difference
        
    def get_frequency(self):
        '''
        Function that picks frequency of fluctuator from 1/f distribution with IR and UV cutoffs.
        '''
        u = np.random.uniform(0, 1)
        return self.lf * (self.hf/self.lf)**u

    def update_fluctuators(self, dt):
        '''
        Function that updates the states of all fluctuators.
        
        Parameters:
            dt (float): Time step for update. dt << minimal period of fluctuators.
        '''
        self.t += dt #Updating time of all fluctuators

        mask = self.t >= self.next_times #Mask that finds fluctuators that should flip

        self.states[mask] *= -1 #Flipping the states of the fluctuators that should flip
        self.next_times[mask] = np.random.exponential(self.periods[mask]) #Finding new times for the flipped fluctuators
        self.t[mask] = 0.0 #Resetting the time of the flipped fluctuators

    def F(self):
        '''
        Function that returns the noise strength at time t.
        '''
        print(max(self.A*np.dot(self.states, self.d)))
        return self.A * np.dot(self.states, self.d)

class SpinBathOperators:
    def __init__(self, N_I):
        '''
        Class that constructs the spin bath operators for N_I nuclear spins.
        Exists to avoid constructing the operators multiple times for each spin bath system.

        Parameters:
            N_I (int): Number of nuclear spins in the bath.
        '''
        self.N_I = N_I
        self.Ix = [self.operator_on_hilbert_subspace(paulix, i+1) for i in range(N_I)]
        self.Iy = [self.operator_on_hilbert_subspace(pauliy, i+1) for i in range(N_I)]
        self.Iz = [self.operator_on_hilbert_subspace(pauliz, i+1) for i in range(N_I)]

        self.etaz = self.operator_on_hilbert_subspace(pauliz, 0) #qubit operator
        self.etax = self.operator_on_hilbert_subspace(paulix, 0) #qubit operator
    
    def operator_on_hilbert_subspace(self, operator, index):
        '''
        Function that gives the correct operator on full Hilbert space.

        Parameters:
            operator (np.ndarray): The operator to be applied on the subspace.
            index (int): The index of the subspace where the operator should be applied.
        Returns:
            np.array: The operator on the full Hilbert space.
        '''
        operator = np.asarray(operator)

        factors = [
            operator if i == index else pauli0 
            for i in range(self.N_I + 1)
        ]

        return reduce(
            lambda left, right: np.kron(left, right),
            factors
        )
    
class SpinBathSystem:
    '''
    Class that encaptures spin bath system. Consists of N_I nuclear spins coupled to a qubit.
    '''

    def __init__(self, N_I, q0, q1, E0, E1, M, L, mean_An, var_An, mean_bn, var_bn, mean_omegan, var_omegan, operators=None, rng=None, mean_coupling=False):
        '''
        Constructor of SpinBathSystem class.

        Parameters:
            N_I (int): Number of nuclear spins in the bath.
            q0 (np.ndarray): State vector for qubit state 0.
            q1 (np.ndarray): State vector for qubit state 1.
            E0 (float): Energy of qubit state 0.
            E1 (float): Energy of qubit state 1.
            M (int): Number of sites in the superconducting region.
            L (int): Number of sites in the normal region.
            mean_An (float): Mean value of the longitudinal noise coupling.
            var_An (float): Variance of the longitudinal noise coupling.
            mean_bn (float): Mean value of the nuclear spin coupling.
            var_bn (float): Variance of the nuclear spin coupling.
            mean_omegan (float): Mean value of the nuclear spin frequencies.
            var_omegan (float): Variance of the nuclear spin frequencies.
            operators (SpinBathOperators): Precomputed spin bath operators. If None, they will be computed.
            rng (np.random.Generator): Random number generator. If None, a new one will be created.
            mean_coupling (bool): Whether to use the mean coupling values.
        '''
        self.N_I = N_I
        self.q0 = q0
        self.q1 = q1

        if rng is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = rng

        self.omegaq = (E1 - E0)/2 #qubit frequency
        self.omegan = self.rng.normal(mean_omegan, var_omegan, size=N_I) #nuclear spin frequencies, assumed to be zero as nothing is said

        #Assigning sites to the nuclear spins
        self.sites = self.rng.choice(np.arange(M, M+L), size=N_I, replace=False) #Random and unique sites for nuclear spins

        #Sampling An for the nuclear spins from normal dist
        self.An = self.rng.normal(mean_An, var_An, size=N_I)

        #Sampling coupling between the nuclear spins
        self.bn = self.rng.normal(mean_bn, var_bn, size=(N_I, N_I))

        self.effective_An = np.zeros_like(self.sites, dtype=complex) #Array storing longitudinal noise coupling

        #Calculating the longitudinal noise coupling for each spin
        for i, j in enumerate(self.sites):
            q0j = q0[8*j:8*(j+1)] #Extracting the 8x1 block for state 0 at site j
            q1j = q1[8*j:8*(j+1)] #Extracting the 8x1 block for state 1 at site j
            d = (q1j.conj().T @ sigmaz@tauz @ q1j - q0j.conj().T @ sigmaz@tauz @ q0j)
            self.effective_An[i] = d

        self.effective_An *= self.An #Multiplying by the sampled An values

        if mean_coupling:
            self.effective_An = np.mean(self.effective_An) * np.ones_like(self.effective_An) #Using mean coupling values

        if operators is None:
            self.operators = SpinBathOperators(N_I)
        else:
            self.operators = operators

        self.H = self.construct_hamiltonian()

        #initializing in a superposition of qubit states and nuclear spins randomly rotated
        self.state = reduce(np.kron, [np.array([1, 1], dtype=complex) / np.sqrt(2)] + [self.random_spin_state() for _ in range(self.N_I)])

        #We expand the state into eigenstates for faster evolution.
        self.eigenvalues, self.eigenstates = np.linalg.eigh(self.H) #diagonalize once

        #expand in eigenstate basis
        self.state = self.eigenstates.conj().T @ self.state

        #finding pi pulse in eigenstate basis
        self.pulse_eigenbasis = self.eigenstates.conj().T @ self.operators.etax @ self.eigenstates
        

    def random_spin_state(self):
        cos_theta = self.rng.uniform(-1.0, 1.0)
        phi = self.rng.uniform(0.0, 2.0 * np.pi)

        return np.array([
            np.sqrt((1.0 + cos_theta) / 2.0),
            np.exp(1j * phi) * np.sqrt((1.0 - cos_theta) / 2.0)
        ], dtype=complex)

    def construct_hamiltonian(self):
        '''
        Constructing the Hamiltonian of the qubit and spin bath.
        The Hamiltonian is defined as in the paper. 
        Returns a 2^(N_I+1) x 2^(N_I+1) matrix.
        '''
        matrix = np.zeros((2**(self.N_I+1), 2**(self.N_I+1)), dtype=complex)

        #adding first the qubit rotation part
        matrix += self.omegaq * self.operators.etaz

        for i in range(self.N_I):
            matrix += 0.5 * self.effective_An[i] * self.operators.etaz @ self.operators.Iz[i]
            matrix += 0.5 * self.omegan[i] * self.operators.Iz[i]

            for j in range(i+1, self.N_I):
                matrix += 0.25*self.bn[i, j]*(
                self.operators.Iz[i] @ self.operators.Iz[j] +
                self.operators.Iy[i] @ self.operators.Iy[j] +
                self.operators.Ix[i] @ self.operators.Ix[j])

        return matrix

    def evolve_state(self, duration):
        '''
        Function that evolves the state for a given duration using the time-evolution operator.
        
        Parameters:
            duration (float): The duration for which to evolve the state.
        '''
        self.state *= np.exp(-2j * np.pi * self.eigenvalues * duration) #evolving in eigenstate basis

    def get_iz_projections(self):
        '''
        Return the expectation value of Iz for each nuclear spin.

        The state is stored in the energy eigenbasis, so it is transformed
        back before applying the product-space Iz operators.
        '''
        original_state = self.eigenstates @ self.state
        return np.array([
            np.real(np.vdot(original_state, Iz @ original_state))
            for Iz in self.operators.Iz
        ])

    def get_effective_field(self):
        '''
        Return the longitudinal field seen by the qubit from each spin.
        '''
        return self.effective_An * self.get_iz_projections()

    def pi_rotation(self):
        '''
        Function that applies a pi rotation to the qubit state.
        '''
        self.state = self.pulse_eigenbasis @ self.state #applying pi pulse in eigenstate basis

    def get_off_diagonal(self):
        original_state = self.eigenstates @ self.state #transforming back to original basis
        qubit_state = original_state.reshape(2, 2**self.N_I)

        return np.sum(qubit_state[0, :] * np.conj(qubit_state[1, :])) #returning the off-diagonal element of the density matrix

class LongRangeSpinBathSystem(SpinBathSystem):
    '''
    Class inheriting from SpinBathSystem that makes the nuclear spin coupling interact with the system at all sites in the normal region.
    
    '''
    def __init__(self, N_I, q0, q1, E0, E1, M, L, mean_An, var_An, mean_bn, var_bn, mean_omegan, var_omegan, operators=None, rng=None):
        '''
        Constructor of SpinBathSystem class.

        Parameters:
            N_I (int): Number of nuclear spins in the bath.
            q0 (np.ndarray): State vector for qubit state 0.
            q1 (np.ndarray): State vector for qubit state 1.
            E0 (float): Energy of qubit state 0.
            E1 (float): Energy of qubit state 1.
            M (int): Number of sites in the superconducting region.
            L (int): Number of sites in the normal region.
            mean_An (float): Mean value of the longitudinal noise coupling.
            var_An (float): Variance of the longitudinal noise coupling.
            mean_bn (float): Mean value of the nuclear spin coupling.
            var_bn (float): Variance of the nuclear spin coupling.
            mean_omegan (float): Mean value of the nuclear spin frequencies.
            var_omegan (float): Variance of the nuclear spin frequencies.
            operators (SpinBathOperators): Precomputed spin bath operators. If None, they will be computed.
            rng (np.random.Generator): Random number generator. If None, a new one will be created.
        '''
        #most of this is exactly as the parent class, but we will change what couplings need to be computed
        self.N_I = N_I
        self.q0 = q0
        self.q1 = q1

        if rng is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = rng

        self.omegaq = (E1 - E0)/2 #qubit frequency
        self.omegan = self.rng.normal(mean_omegan, var_omegan, size=N_I) #nuclear spin frequencies, assumed to be zero as nothing is said

        #Sampling An for the nuclear spins from normal dist
        self.An = self.rng.normal(mean_An, var_An, size=N_I)

        #Sampling coupling between the nuclear spins
        self.bn = self.rng.normal(mean_bn, var_bn, size=(N_I, N_I))

        self.normal_sites = np.arange(0, 2*M+L, dtype=int) #Normal sites in the wire
        self.couplings = np.zeros(2*M+L, dtype=complex) #Array for storing the spin projection for each site in the normal region

        #Calculating the longitudinal noise coupling for each spin
        for i, j in enumerate(self.normal_sites):
            q0j = q0[8*j:8*(j+1)] #Extracting the 8x1 block for state 0 at site j
            q1j = q1[8*j:8*(j+1)] #Extracting the 8x1 block for state 1 at site j
            d = (q1j.conj().T @ sigmaz@tauz @ q1j - q0j.conj().T @ sigmaz@tauz @ q0j)
            self.couplings[i] = d

        #we only need the sum over the couplings in the normal region. Making the array into a constant
        self.couplings = np.sum(self.couplings)

        if operators is None:
            self.operators = SpinBathOperators(N_I)
        else:
            self.operators = operators

        self.H = self.construct_hamiltonian()

        #initializing in a superposition of qubit states and nuclear spins randomly rotated
        self.state = reduce(np.kron, [np.array([1, 1], dtype=complex) / np.sqrt(2)] + [self.random_spin_state() for _ in range(self.N_I)])

        #We expand the state into eigenstates for faster evolution.
        self.eigenvalues, self.eigenstates = np.linalg.eigh(self.H) #diagonalize once

        #expand in eigenstate basis
        self.state = self.eigenstates.conj().T @ self.state

        #finding pi pulse in eigenstate basis
        self.pulse_eigenbasis = self.eigenstates.conj().T @ self.operators.etax @ self.eigenstates

    def construct_hamiltonian(self):
        '''
        Constructing the Hamiltonian of the qubit and spin bath.
        The Hamiltonian is defined as in the paper except for an extra sum making all spins interact with all sites. 
        Returns a 2^(N_I+1) x 2^(N_I+1) matrix.
        '''
        matrix = np.zeros((2**(self.N_I+1), 2**(self.N_I+1)), dtype=complex)

        #adding first the qubit rotation part
        matrix += self.omegaq * self.operators.etaz

        for i in range(self.N_I):
            matrix += 0.5 * self.An[i] * self.couplings * self.operators.etaz @ self.operators.Iz[i] #qubit coupling to nuclear spin
            matrix += 0.5 * self.omegan[i] * self.operators.Iz[i] #nuclear spin frequency term

            for j in range(i+1, self.N_I): #nuclear spin-spin interaction
                matrix += 0.25*self.bn[i, j]*(
                self.operators.Iz[i] @ self.operators.Iz[j] +
                self.operators.Iy[i] @ self.operators.Iy[j] +
                self.operators.Ix[i] @ self.operators.Ix[j])

        return matrix
        
# %%
