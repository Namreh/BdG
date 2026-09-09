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

class TLS:
    '''
    Two level fluctuator system.
    '''
    def __init__(self, f, j, d):
        '''
        Initialize the class
        
        Parameters:
            f (float): Frequency of the fluctuator.
            j (int): Lattice site index of the fluctuator.
        '''

        self.f = f #Frequency of fluctuation
        self.period = 1/f #Period of fluctuation
        self.j = j #Lattice site index of the fluctuator.
        self.state = np.random.choice([-1, 1]) #Random initial state +-1
        self.t = 0.0 #Initial time
        self.d = d #Matrix element difference for the fluctuator

        #Find time until next flip
        self.next_time = np.random.exponential(self.period)

    def update_state(self, dt):
        self.t += dt #Update time
        if self.t >= self.next_time: #TODO: check this stuff
            self.state *= -1
            self.next_time = np.random.exponential(self.period) #Find time until next flip
            self.t = 0.0 #Reset time

class TelegraphNoiseOLD:
    '''
    Class that models telegraph noise in qubit system.
    '''
    def __init__(self, A, Dj, N, Nt, lf, hf, q0, q1):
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

        self.fluctuators = []
        for _ in range(Nt):
            f = self.get_frequency() #random frequency from 1/f distribution
            j = np.random.randint(0, N) #random site between 0 and N-1

            #ensuring no overlap of fluctuators.
            while any(fluctuator.j == j for fluctuator in self.fluctuators):
                j = np.random.randint(0, N)

            q0j = q0[8*j:8*(j+1)] #Extracting the 8x1 block for state 0 at site j
            q1j = q1[8*j:8*(j+1)] #Extracting the 8x1 block for state 1 at site j
            d = (q0j.conj().T @ self.Dj @ q0j - q1j.conj().T @ self.Dj @ q1j)/2 #matrix element difference
            

            self.fluctuators.append(TLS(f, j, d))#adding a new fluctuator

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
            dt (float): Time step for update.
        '''
        for fluctuator in self.fluctuators:
            fluctuator.update_state(dt)

    def F(self):
        '''
        Function that returns the noise strength at time t.
        '''
        sum = 0.0
        for fluctuator in self.fluctuators:
            sum += fluctuator.state*fluctuator.d
        return self.A*sum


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
        self.sites = np.random.choice(normal_sites, size=Nt, replace=False) # Random and unique sites for fluctuators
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
        return self.A * np.dot(self.states, self.d)