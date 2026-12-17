'''
Tight-binding implementation of the BdG Hamiltonian of a 2D Josephson junction based on a semiconducting ribbon with proximity induced altermagnetism.

Author: Herman Neple
'''
#%%
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

#DEFINING NEEDED PAULI MATRICES
pauli0 = np.eye(2) #identity matrix
paulix = np.array([[0, 1], [1, 0]])
pauliy = np.array([[0, -1j], [1j, 0]])
pauliz = np.array([[1, 0], [0, -1]])

#Spin pauli matrices in 4x4 form
sigmaz = np.kron(pauli0, pauliz)
sigmax = np.kron(pauli0, paulix)
sigmay = np.kron(pauli0, pauliy)

#Nambu pauli matrices in 4x4 form
tauz = np.kron(pauliz, pauli0)
taux = np.kron(paulix, pauli0)
tauy = np.kron(pauliy, pauli0)

def spin_expectation(state):
    '''
    Function to calculate the expectation value of the spin operator in z.
    
    Parameters:
        state : array_like
            The state vector for which to calculate the spin expectation value.
    Returns:
        float: The expectation value of the spin operator in z.
    '''
    Sigmaz = sp.sparse.kron(sp.sparse.eye(len(state)//4), sp.sparse.csr_matrix(sigmaz@tauz))

    return np.real(np.vdot(state, Sigmaz @ state))

def charge_expectation(state):
    '''
    Function to calculate the expectation value of the charge operator.
    
    Parameters:
        state : array_like
            The state vector for which to calculate the charge expectation value.
    Returns:
        float: The expectation value of the charge operator.
    '''
    Tauz = sp.sparse.kron(sp.sparse.eye(len(state)//4), sp.sparse.csr_matrix(tauz))

    return np.real(np.vdot(state, Tauz @ state))


def track_eigenstates(eigenstates_list, extra_lists=None, extra_weights=None):
    '''
    Function to reorder eigenstates based on maximum overlap between consecutive eigenstates.

    Parameters:
        eigenstates_list: Eigenvectors for each parameter value, shaped
            (number of parameter values, Hilbert-space dimension, number of eigenstates).
        extra_lists: Additional values to use when tracking and reorder alongside
            the eigenstates. Each array should have shape
            (number of parameter values, number of eigenstates).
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
            if scale == 0:
                continue
            cost_matrix += extra_weights[j] * np.abs(extra_list[i-1][:, np.newaxis]-extra_list[i]) / scale

        _, col_ind = linear_sum_assignment(cost_matrix) #Hungarian algorithm maximizes state overlap globally

        #reordering the eigenstates based on the column indices from the Hungarian algorithm
        eigenstates_list[i] = eigenstates_list[i][:, col_ind]
        for extra_list in extra_lists:
            extra_list[i] = extra_list[i][col_ind]


class Hamiltonian:
    def __init__(self, t, mu, lam, theta_AM, phi, Delta, Ey, U, M, L, W):
        self.t = t
        self.mu = mu
        self.lam = lam
        self.theta_AM = theta_AM
        self.phi = phi
        self.Delta = Delta
        self.Ey = Ey
        self.M = M
        self.L = L
        self.W = W
        self.U = U

        self.Nx = 2*M + L

        self.H = self.create_hamiltonian()

    def create_hamiltonian(self):
        '''
        Constructs the Hamiltonian of the system using kronecker products for efficiency.
        '''
        #defining much used functions
        kron = sp.sparse.kron
        diags = sp.sparse.diags

        ix = np.arange(self.Nx)#defining the sites in x

        theta = ((ix >= self.M) & (ix < self.M + self.L)).astype(float) #defines the junction
        #thetax = ((ix >= self.M - 1) & (ix < self.M + self.L)).astype(float) #defines the junction with one extra site on each side for hopping
        thetab = 0.5*(theta + np.concatenate((theta[1:], [0.0]))) #bond i -> i+1 gets average of its two sites
        thetaL = (ix < self.M).astype(float) #defines the left lead
        thetaR = (ix >= self.M + self.L).astype(float) #defines the right lead
        thetaU = ((ix == self.M - 1) | (ix == self.M + self.L)).astype(float) #first SC site on each side of the junction

        Ix = sp.sparse.eye(self.Nx)
        Iy = sp.sparse.eye(self.W)
        Dx = diags(np.ones(self.Nx - 1), -1)
        Dy = diags(np.ones(self.W - 1), -1)
        DxAM = Dx @ diags(thetab)
        Y = diags((np.arange(self.W) - (self.W - 1)/2))
        
        #defining the hopping terms
        hopping = kron(kron(Dx, Iy) + kron(Ix, Dy), -self.t*tauz) #t hopping in x and y
        hopping += kron(kron(DxAM, Iy) - kron(diags(theta), Dy), self.lam*self.t*np.cos(2*self.theta_AM)*sigmaz@tauz) #n.n. AM hopping, + on x, - on y
        hopping += kron(kron(DxAM, Dy) - kron(DxAM, Dy.T), 0.5*self.lam*self.t*np.sin(2*self.theta_AM)*sigmaz@tauz) #n.n.n. AM hopping, + on (a,a), - on (a,-a)
        hopping = hopping + hopping.conj().T

        #onsite
        H0 = hopping + kron(kron(Ix, Iy), -self.mu*tauz) + kron(kron(diags(theta), Y), self.Ey*tauz)

        #adding barrier at interfaces
        H0 += kron(kron(diags(thetaU), Iy), self.U*tauz)

        Pc = kron(kron(diags(thetaL + thetaR), Iy), self.Delta*sigmay@tauy)
        Ps = kron(kron(diags(thetaR - thetaL), Iy), self.Delta*sigmay@taux)

        self.H0, self.Pc, self.Ps = H0.tocsr(), Pc.tocsr(), Ps.tocsr()

        H = self.H0 + np.cos(self.phi/2)*self.Pc + np.sin(self.phi/2)*self.Ps

        H.eliminate_zeros()

        return H

    def diagonalize(self, v0=None):
        '''
        Diagonalizes the Hamiltonian and returns the eigenvalues and eigenvectors.
        '''
        eigenvalues, eigenvectors = sp.sparse.linalg.eigsh(self.H, k=8, sigma=0.0, which='LM', v0=v0)

        return eigenvalues, eigenvectors
#%%
if __name__ == "__main__":
    # Example parameters
    t = 1.0
    lam = 0.2
    theta_AM = np.pi/4
    mu = -4 + 0.5/8
    Delta = 6.25e-4
    Ey = 0.006
    M = 2000
    L = 24
    W = 20
    U = 0

    phi_vals = np.linspace(0, 2 * np.pi, 21)

    eigenvalues_list = []
    charges_list = []
    spins_list = []
    eigenstates_list = []

    last_eigenstates = None
    for phi in tqdm(phi_vals, desc="Calculating eigenvalues"):
        hamiltonian = Hamiltonian(t, mu, lam, theta_AM, phi, Delta, Ey, U, M, L, W)
        eigenvalues, eigenstates = hamiltonian.diagonalize(v0=last_eigenstates)


        #order eigenvalues
        order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenstates = eigenstates[:, order]

        #keep only positive eigenvalues
        positive_indices = eigenvalues > 0
        eigenvalues = eigenvalues[positive_indices]
        eigenstates = eigenstates[:, positive_indices]

        last_eigenstates = eigenstates[:, 0].copy()

        #calculate spin
        spins = np.array([spin_expectation(eigenstates[:, i]) for i in range(eigenstates.shape[1])])

        #calculate charge
        charges = np.array([charge_expectation(eigenstates[:, i]) for i in range(eigenstates.shape[1])])

        eigenvalues_list.append(eigenvalues)
        eigenstates_list.append(eigenstates)
        spins_list.append(spins)
        charges_list.append(charges)

    eigenvalues_list = np.array(eigenvalues_list)
    eigenstates_list = np.array(eigenstates_list)
    spins_list = np.array(spins_list)
    charges_list = np.array(charges_list)

    #divide by Delta to get dimensionless eigenvalues
    eigenvalues_list /= Delta

    plt.plot(phi_vals, eigenvalues_list)
    plt.xlabel('Phase difference (phi)')
    plt.ylabel('Eigenvalues')
    plt.title('Eigenvalues of the BdG Hamiltonian vs Phase Difference')
    plt.grid()
    plt.show()
    plt.plot(phi_vals, spins_list)
    plt.xlabel('Phase difference (phi)')
    plt.ylabel('Spin expectation value')
    plt.title('Spin expectation value vs Phase Difference')
    plt.grid()
    plt.show()
    plt.plot(phi_vals, charges_list)
    plt.xlabel('Phase difference (phi)')
    plt.ylabel('Charge expectation value')
    plt.title('Charge expectation value vs Phase Difference')
    plt.grid()
    plt.show()
    #%%

    #checking if matrix element between <1| tau_z |0> is zero or not
    print("Matrix element <1| tau_z |0>:")

    #pick out eigenstates for phi = pi/2
    phi_index = np.argmin(np.abs(phi_vals - np.pi/2))


    eigenstate_0 = eigenstates_list[phi_index][:, 0]
    eigenstate_1 = eigenstates_list[phi_index][:, 1]
    Tauz = sp.sparse.kron(sp.sparse.eye(len(eigenstate_0)//4), sp.sparse.csr_matrix(tauz))

    matrix_element = np.vdot(eigenstate_1, Tauz @ eigenstate_0)

    print(f"<1| tau_z |0> = {matrix_element}")
# %%
