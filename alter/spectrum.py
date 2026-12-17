'''
Tight-binding implementation of the BdG Hamiltonian of a 2D Josephson junction based on a semiconducting ribbon with proximity induced altermagnetism.

In here we diagonalize the Hamiltonian for different parameters.

Author: Herman Neple
'''
#%%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
plt.style.use('../style.mplstyle')
from alter import Hamiltonian, sigmaz, tauz, spin_expectation, charge_expectation, track_eigenstates
from tqdm import tqdm

def finish_report_plot(fig, ax, filename):
    '''
    Helper function to save and display a report-ready plot.
    '''
    plots_dir = Path(__file__).with_name("plots")
    plots_dir.mkdir(exist_ok=True)
    fig.savefig(plots_dir / filename, format="pdf")
    plt.show()


#helper functions
def diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W, keep_negative=False):
    '''
    Function to diagonalize and calculate spin and charge differences. Implemented to reduce code duplication.
    '''
    #initialize and diagonalize
    hamiltonian = Hamiltonian(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W)
    eigenvalues, eigenstates = hamiltonian.diagonalize()

    #order eigenvalues
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenstates = eigenstates[:, order]

    positive_indices = eigenvalues > 0
    if not keep_negative:
        #keep only positive eigenvalues
        eigenvalues = eigenvalues[positive_indices]
        eigenstates = eigenstates[:, positive_indices]
        positive_eigenstates = eigenstates
    else:
        positive_eigenstates = eigenstates[:, positive_indices].copy()

    #calculate spin
    total_spins = np.array([spin_expectation(eigenstates[:, i]) for i in range(eigenstates.shape[1])])

    #calculate charge
    total_charges = np.array([charge_expectation(eigenstates[:, i]) for i in range(eigenstates.shape[1])])

    #pick out two lowest positive energy eigenstates for spin and charge difference calculations
    q0 = np.array(positive_eigenstates[:, 0].copy())
    q1 = np.array(positive_eigenstates[:, 1].copy())

    #calculating the local spin differences between q0 and q1
    site_states_0 = q0.reshape(((2*M+L)*W, 4))
    site_states_1 = q1.reshape(((2*M+L)*W, 4))

    spins_exp_0 = np.real(np.einsum('si,ij,sj->s', site_states_0.conj(), sigmaz@tauz, site_states_0))
    spins_exp_1 = np.real(np.einsum('si,ij,sj->s', site_states_1.conj(), sigmaz@tauz, site_states_1))

    spin_diff = np.linalg.norm(spins_exp_1 - spins_exp_0)

    #calculating the local charge differences between q0 and q1
    charges_exp_0 = np.real(np.einsum('si,ij,sj->s', site_states_0.conj(), tauz, site_states_0))
    charges_exp_1 = np.real(np.einsum('si,ij,sj->s', site_states_1.conj(), tauz, site_states_1))
    charge_diff = np.linalg.norm(charges_exp_1 - charges_exp_0)

    return eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff

#%%
'''
Produce the dispersion of the Hamiltonian
'''
def dispersion(kx, t, mu, lam, theta, W, Ey):
    H = np.zeros((4*W, 4*W), dtype=complex)

    # We fill in the on-site terms first
    for i in range(W):
        H[4*i:4*i+4, 4*i:4*i+4] = -(mu + 2*t*np.cos(kx))*tauz + 2*t*lam*np.cos(2*theta)*np.cos(kx)*tauz@sigmaz + Ey*(i - (W-1)/2)*tauz

        #hopping in y and h.c.
        if i < W-1:
            H[4*(i+1):4*(i+1)+4, 4*i:4*i+4] = -t*tauz - t*lam*np.cos(2*theta)*tauz@sigmaz - 1j*t*lam*np.sin(2*theta)*np.sin(kx)*tauz@sigmaz
            H[4*i:4*i+4, 4*(i+1):4*(i+1)+4] = -t*tauz - t*lam*np.cos(2*theta)*tauz@sigmaz + 1j*t*lam*np.sin(2*theta)*np.sin(kx)*tauz@sigmaz

    #diagonalize the Hamiltonian
    E, states = np.linalg.eigh(H)
    return E, states, H

kx_values = np.linspace(-1, 1, 100)

#define the parameters
t = 1.0
mu = -4*t + 0.05
theta = 0
W = 20
Ey = 0.0*t

#indices of the electron spin up and spin down components so we only solve for those blocks
eu = []
ed = []
for i in range(W):
    for a in range(4):
        if tauz[a,a].real == 1 and sigmaz[a,a].real == 1:
            eu.append(4*i + a)
        if tauz[a,a].real == 1 and sigmaz[a,a].real == -1:
            ed.append(4*i + a)

#first without AM lam = 0
lam = 0.0
E_up_no_AM = []
E_down_no_AM = []
for kx in kx_values:
    E, states, H = dispersion(kx, t, mu, lam, theta, W, Ey)

    #diagonalize the electron spin up and spin down blocks separately
    E_up_no_AM.append(np.linalg.eigvalsh(H[np.ix_(eu, eu)]))
    E_down_no_AM.append(np.linalg.eigvalsh(H[np.ix_(ed, ed)]))

lam = 0.2
E_up = []
E_down = []
for kx in kx_values:
    E, states, H = dispersion(kx, t, mu, lam, theta, W, Ey)

    #diagonalize the electron spin up and spin down blocks separately
    E_up.append(np.linalg.eigvalsh(H[np.ix_(eu, eu)]))
    E_down.append(np.linalg.eigvalsh(H[np.ix_(ed, ed)]))

fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")

#add labels to give spin up and spin down
ax.text(-0.26, 0.011, r'$\boldsymbol{\uparrow}$', color='tab:blue', fontsize=14)
ax.text(-0.15, -0.025, r'$\boldsymbol{\downarrow}$', color='tab:red', fontsize=14)
ax.plot(kx_values, E_up, color='tab:blue', label='Spin up', linestyle='-')
ax.plot(kx_values, E_down, color='tab:red', label='Spin down', linestyle='--')
ax.plot(kx_values, E_up_no_AM, color='tab:gray', label='Spin up no AM', linestyle=':')
#horizontal line at E=0
ax.axhline(0, color='black', linestyle='--', linewidth=0.5)
ax.set_ylim(-0.04,0.035)
ax.set_xlim(-0.3,0.3)
ax.set_xlabel(r'$k_x$')
ax.set_ylabel(r'$E\,[t]$')
ax.set_xticks([-0.3, 0, 0.3], labels=[r'$-0.3$', r'$0$', r'$0.3$'])
finish_report_plot(fig, ax, "dispersion_relation_kx2ky2.pdf")
#print the kx value that crosses E= 0 for spin up and spin down of lowest transverse mode
#find crossing
E_up = np.array(E_up)
E_down = np.array(E_down)
up_idx = np.flatnonzero(E_up[:-1, 0] * E_up[1:, 0] < 0)[-1]
down_idx = np.flatnonzero(E_down[:-1, 0] * E_down[1:, 0] < 0)[-1]
crossing_up = kx_values[up_idx] - E_up[up_idx, 0] * np.diff(kx_values)[up_idx] / np.diff(E_up[:, 0])[up_idx]
crossing_down = kx_values[down_idx] - E_down[down_idx, 0] * np.diff(kx_values)[down_idx] / np.diff(E_down[:, 0])[down_idx]
print("kx value for spin up crossing E=0: ", crossing_up)
print("kx value for spin down crossing E=0: ", crossing_down)
print("difference", crossing_up - crossing_down)

#doing the same with theta pi/4
theta = np.pi/4
lam = 0.2
Ey = 0.0
E_up = []
E_down = []
for kx in kx_values:
    E, states, H = dispersion(kx, t, mu, lam, theta, W, Ey)

    #diagonalize the electron spin up and spin down blocks separately
    E_up.append(np.linalg.eigvalsh(H[np.ix_(eu, eu)]))
    E_down.append(np.linalg.eigvalsh(H[np.ix_(ed, ed)]))

fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(kx_values, E_up, color='tab:blue', label='Spin up')
ax.plot(kx_values, E_down, color='tab:red', label='Spin down', linestyle='--')
ax.plot(kx_values, E_up_no_AM, color='tab:gray', label='Spin up no AM', linestyle=':')
ax.axhline(0, color='black', linestyle='--', linewidth=0.5)
ax.set_xlim(-0.3,0.3)
ax.set_ylim(-0.04,0.035)
ax.set_xlabel(r'$k_x$')
ax.set_ylabel(r'$E\,[t]$')
ax.set_xticks([-0.3, 0, 0.3], labels=[r'$-0.3$', r'$0$', r'$0.3$'])
finish_report_plot(fig, ax, "dispersion_relation_kxky.pdf")
#%%
#Corresponding legend
from matplotlib.lines import Line2D
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='tab:blue', linestyle='-'),
           Line2D([0], [0], color='tab:red', linestyle='--'),
           Line2D([0], [0], color='tab:gray', linestyle=':')]
labels = [r'spin $\uparrow$', r'spin $\downarrow$', r'$\lambda=0$']
fig.legend(handles, labels, loc='center', ncol=3, frameon=False, handlelength=2.5, columnspacing=2)
plt.savefig('./plots/AM_dispersion_legend.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
#%%
'''
------------------------------------------
Diagonalization for range of parameters under here
------------------------------------------
'''

# Angle convention: theta=0 -> kx2ky2; theta=pi/4 -> kxky.

'''
Varying the phase difference phi and diagonalizing to find Andreev bound states + spin and charge expectation values
'''
#general parameters
t = 1.0
Delta = 1e-3*t
lam = 0.1
mu = -4*t + 0.05
Ey = 0.00*t
M = 1500
L = 80
W = 20
U = 0
reflection_U = 0.15*t

phi_vals = np.linspace(0, 2*np.pi, 21)

eigenvalues_kx2ky2_t0_phi = []
charges_kx2ky2_t0_phi = []
spins_kx2ky2_t0_phi = []
eigenstates_kx2ky2_t0_phi = []
spin_diff_kx2ky2_t0_phi = []
charge_diff_kx2ky2_t0_phi = []

eigenvalues_kx2ky2_t1_phi = []
charges_kx2ky2_t1_phi = []
spins_kx2ky2_t1_phi = []
eigenstates_kx2ky2_t1_phi = []
spin_diff_kx2ky2_t1_phi = []
charge_diff_kx2ky2_t1_phi = []


#first for theta=0
theta = 0
for phi in tqdm(phi_vals, desc="Calculating eigenvalues for theta=0"):
    U=0.0
    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W, keep_negative=True)

    eigenvalues_kx2ky2_t0_phi.append(eigenvalues)
    eigenstates_kx2ky2_t0_phi.append(eigenstates)
    spins_kx2ky2_t0_phi.append(total_spins)
    charges_kx2ky2_t0_phi.append(total_charges)
    spin_diff_kx2ky2_t0_phi.append(spin_diff)
    charge_diff_kx2ky2_t0_phi.append(charge_diff)

    #do the same for reduced transmission
    U = reflection_U

    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W, keep_negative=True)

    eigenvalues_kx2ky2_t1_phi.append(eigenvalues)
    eigenstates_kx2ky2_t1_phi.append(eigenstates)
    spins_kx2ky2_t1_phi.append(total_spins)
    charges_kx2ky2_t1_phi.append(total_charges)
    spin_diff_kx2ky2_t1_phi.append(spin_diff)
    charge_diff_kx2ky2_t1_phi.append(charge_diff)

eigenvalues_kxky_t0_phi = []
charges_kxky_t0_phi = []
spins_kxky_t0_phi = []
eigenstates_kxky_t0_phi = []
spin_diff_kxky_t0_phi = []
charge_diff_kxky_t0_phi = []

eigenvalues_kxky_t1_phi = []
charges_kxky_t1_phi = []
spins_kxky_t1_phi = []
eigenstates_kxky_t1_phi = []
spin_diff_kxky_t1_phi = []
charge_diff_kxky_t1_phi = []


#first for theta=pi/4
theta = np.pi/4
for phi in tqdm(phi_vals, desc="Calculating eigenvalues for theta=pi/4"):
    U=0.0
    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W, keep_negative=True)

    eigenvalues_kxky_t0_phi.append(eigenvalues)
    eigenstates_kxky_t0_phi.append(eigenstates)
    spins_kxky_t0_phi.append(total_spins)
    charges_kxky_t0_phi.append(total_charges)
    spin_diff_kxky_t0_phi.append(spin_diff)
    charge_diff_kxky_t0_phi.append(charge_diff)

    #do the same for reduced transmission
    U = reflection_U
    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W, keep_negative=True)
    
    eigenvalues_kxky_t1_phi.append(eigenvalues)
    eigenstates_kxky_t1_phi.append(eigenstates)
    spins_kxky_t1_phi.append(total_spins)
    charges_kxky_t1_phi.append(total_charges)
    spin_diff_kxky_t1_phi.append(spin_diff)
    charge_diff_kxky_t1_phi.append(charge_diff)

#make everything into numpy arrays
eigenvalues_kx2ky2_t0_phi = np.array(eigenvalues_kx2ky2_t0_phi)
eigenvalues_kx2ky2_t1_phi = np.array(eigenvalues_kx2ky2_t1_phi)
eigenvalues_kxky_t0_phi = np.array(eigenvalues_kxky_t0_phi)
eigenvalues_kxky_t1_phi = np.array(eigenvalues_kxky_t1_phi)

spins_kx2ky2_t0_phi = np.array(spins_kx2ky2_t0_phi)
spins_kx2ky2_t1_phi = np.array(spins_kx2ky2_t1_phi)
spins_kxky_t0_phi = np.array(spins_kxky_t0_phi)
spins_kxky_t1_phi = np.array(spins_kxky_t1_phi)
charges_kx2ky2_t0_phi = np.array(charges_kx2ky2_t0_phi)
charges_kx2ky2_t1_phi = np.array(charges_kx2ky2_t1_phi)
charges_kxky_t0_phi = np.array(charges_kxky_t0_phi)
charges_kxky_t1_phi = np.array(charges_kxky_t1_phi)


#track to give best continuity across diagonalization
track_eigenstates(eigenstates_kx2ky2_t0_phi, extra_lists=[eigenvalues_kx2ky2_t0_phi, spins_kx2ky2_t0_phi, charges_kx2ky2_t0_phi])
track_eigenstates(eigenstates_kx2ky2_t1_phi, extra_lists=[eigenvalues_kx2ky2_t1_phi, spins_kx2ky2_t1_phi, charges_kx2ky2_t1_phi])
track_eigenstates(eigenstates_kxky_t0_phi, extra_lists=[eigenvalues_kxky_t0_phi, spins_kxky_t0_phi, charges_kxky_t0_phi])
track_eigenstates(eigenstates_kxky_t1_phi, extra_lists=[eigenvalues_kxky_t1_phi, spins_kxky_t1_phi, charges_kxky_t1_phi])

# %%
'''
Plotting the results of phi variation for theta=0 and theta=pi/4, for both U=0 and U=0.15t
'''
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")

colors = ['tab:purple', 'tab:red', 'tab:pink', 'tab:green', 'tab:orange', 'tab:gray', 'tab:blue', 'tab:brown']

for i in range(eigenvalues_kx2ky2_t0_phi.shape[1]):
    ax.plot(phi_vals, eigenvalues_kx2ky2_t0_phi[:, i], color=colors[i], linestyle='-')

for i in range(eigenvalues_kxky_t0_phi.shape[1]):
    ax.plot(phi_vals, eigenvalues_kxky_t0_phi[:, i], color='tab:grey', linestyle=':')
ax.text(np.pi/2, 0.0002, r'$\boldsymbol{\uparrow}$', color='tab:orange', fontsize=12)
ax.text(3*np.pi/4, 0.0005, r'$\boldsymbol{\downarrow}$', color='tab:blue', fontsize=12)
ax.text(13*np.pi/10, -0.0002, r'$\boldsymbol{\downarrow}$', color='tab:green', fontsize=12)
ax.text(9*np.pi/8, -0.0006, r'$\boldsymbol{\uparrow}$', color='tab:red', fontsize=12)
ax.axvspan(np.pi-0.3, np.pi+0.3, color='black', linestyle='--', linewidth=0.5, alpha=0.1)
ax.axhline(0, color='black', linestyle='--', linewidth=0.5)
ax.set_yticks([-0.001, 0, 0.001], labels=[r'$-\Delta$', r'$0$', r'$\Delta$'])
ax.set_ylim(-0.001, 0.001)
ax.set_xlim(0, 2*np.pi)
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi], labels=[r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$E$')
finish_report_plot(fig, ax, "ABS_spectrum_phi_variation.pdf")
#%%
colors = ['tab:purple', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:orange', 'tab:blue', 'tab:green', 'tab:red']
#doing the same for reflection
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")

for i in range(eigenvalues_kx2ky2_t1_phi.shape[1]):
    ax.plot(phi_vals, eigenvalues_kx2ky2_t1_phi[:, i], color=colors[i], linestyle='-')
for i in range(eigenvalues_kxky_t1_phi.shape[1]):
    ax.plot(phi_vals, eigenvalues_kxky_t1_phi[:, i], color='tab:grey', linestyle=':')
ax.text(np.pi/2, 0.00045, r'$\boldsymbol{\uparrow}$', color='tab:orange', fontsize=12)
ax.text(3*np.pi/4, 0.00075, r'$\boldsymbol{\downarrow}$', color='tab:blue', fontsize=12)
ax.set_yticks([0, 0.0005, 0.001], labels=[r'$0$', r'$\Delta/2$', r'$\Delta$'])
ax.set_ylim(0, 0.001)
ax.set_xlim(0, 2*np.pi)
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi], labels=[r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$E$')
finish_report_plot(fig, ax, "ABS_spectrum_phi_variation_barrier.pdf")

#%%
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='k', linestyle='-'),
           Line2D([0], [0], color='tab:gray', linestyle=':', linewidth=2),
           Patch(facecolor='tab:gray', alpha=0.2)]
labels = [r'$\theta=0$', r'$\theta=\pi/4$', 'lowest levels same spin']
fig.legend(handles, labels, loc='center', ncol=3, frameon=False, handlelength=2.5, columnspacing=2)
plt.savefig('./plots/AM_spectrum_ABS_phi_legend.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
#%%
#picking out the correct states to show the charges off: the two lowest positive energies for each phi value
charges_kx2ky2_t0_phi_sorted = []
charges_kx2ky2_t1_phi_sorted = []
for i in range(len(phi_vals)):
    positive_indices = eigenvalues_kx2ky2_t0_phi[i] > 0
    sorted_indices = np.argsort(eigenvalues_kx2ky2_t0_phi[i][positive_indices])
    charges_kx2ky2_t0_phi_sorted.append(charges_kx2ky2_t0_phi[i][positive_indices][sorted_indices[:2]])

    positive_indices = eigenvalues_kx2ky2_t1_phi[i] > 0
    sorted_indices = np.argsort(eigenvalues_kx2ky2_t1_phi[i][positive_indices])
    charges_kx2ky2_t1_phi_sorted.append(charges_kx2ky2_t1_phi[i][positive_indices][sorted_indices[:2]])

charges_kx2ky2_t0_phi_sorted = np.array(charges_kx2ky2_t0_phi_sorted)
charges_kx2ky2_t1_phi_sorted = np.array(charges_kx2ky2_t1_phi_sorted)

#plotting charges for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(phi_vals, charges_kx2ky2_t0_phi_sorted[:, 0], color='tab:orange', linestyle='--')
ax.plot(phi_vals, charges_kx2ky2_t0_phi_sorted[:, 1], color='tab:blue', linestyle='--')
ax.plot(phi_vals, charges_kx2ky2_t1_phi_sorted[:, 0], color='tab:orange', linestyle='-')
ax.plot(phi_vals, charges_kx2ky2_t1_phi_sorted[:, 1], color='tab:blue', linestyle='-')
ax.text(np.pi/2, 0.085, r'$\boldsymbol{\uparrow}$', color='tab:orange', fontsize=12)
ax.text(np.pi, 0.055, r'$\boldsymbol{\downarrow}$', color='tab:blue', fontsize=12)
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$Q\,[e]$')
ax.set_ylim(-0.075, 0.12)
ax.set_xlim(0, 2*np.pi)
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
              labels=[r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
finish_report_plot(fig, ax, "ABS_charge_phi_variation.pdf")
#%%
#plotting local spin differences for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(phi_vals, spin_diff_kx2ky2_t0_phi, color='tab:purple', linestyle='--')
ax.plot(phi_vals, spin_diff_kx2ky2_t1_phi, color='tab:purple', linestyle='-')
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$\delta S_z \, [\hbar/2]$')
ax.set_xlim(0, 2*np.pi)
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
              labels=[r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
finish_report_plot(fig, ax, "ABS_spin_difference_phi_variation.pdf")

#plotting local charge differences for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(phi_vals, charge_diff_kx2ky2_t0_phi, color='tab:purple', linestyle='--')
ax.plot(phi_vals, charge_diff_kx2ky2_t1_phi, color='tab:purple', linestyle='-')
ax.set_xlabel(r'$\phi$')
ax.set_ylabel(r'$\delta Q \,[e]$')
ax.set_xlim(0, 2*np.pi)
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
              labels=[r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
finish_report_plot(fig, ax, "ABS_charge_difference_phi_variation.pdf")
# %%
'''
Varying the external gate field and looking at the ABS spectrum.
'''

#general parameters
t = 1.0
Delta = 1e-3*t
lam = 0.1
mu = -4*t + 0.05
phi = np.pi/2 # this is about a maximum symmetry breaking
M = 1500
L = 80
W = 20
U = 0

Ey_vals = np.linspace(0, 0.02*t, 42)

eigenvalues_kx2ky2_t0_Ey = []
charges_kx2ky2_t0_Ey = []
spins_kx2ky2_t0_Ey = []
eigenstates_kx2ky2_t0_Ey = []
spin_diff_kx2ky2_t0_Ey = []
charge_diff_kx2ky2_t0_Ey = []

eigenvalues_kx2ky2_t1_Ey = []
charges_kx2ky2_t1_Ey = []
spins_kx2ky2_t1_Ey = []
eigenstates_kx2ky2_t1_Ey = []
spin_diff_kx2ky2_t1_Ey = []
charge_diff_kx2ky2_t1_Ey = []

#first for theta=0
theta = 0
for Ey in tqdm(Ey_vals, desc="Calculating eigenvalues for theta=0"):
    U=0.0
    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W)

    eigenvalues_kx2ky2_t0_Ey.append(eigenvalues)
    eigenstates_kx2ky2_t0_Ey.append(eigenstates)
    spins_kx2ky2_t0_Ey.append(total_spins)
    charges_kx2ky2_t0_Ey.append(total_charges)
    spin_diff_kx2ky2_t0_Ey.append(spin_diff)
    charge_diff_kx2ky2_t0_Ey.append(charge_diff)
    #do the same for reduced transmission
    U = reflection_U

    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W)

    eigenvalues_kx2ky2_t1_Ey.append(eigenvalues)
    eigenstates_kx2ky2_t1_Ey.append(eigenstates)
    spins_kx2ky2_t1_Ey.append(total_spins)
    charges_kx2ky2_t1_Ey.append(total_charges)
    spin_diff_kx2ky2_t1_Ey.append(spin_diff)
    charge_diff_kx2ky2_t1_Ey.append(charge_diff)

#%%
#make everything into numpy arrays
eigenvalues_kx2ky2_t0_Ey = np.array(eigenvalues_kx2ky2_t0_Ey)
eigenvalues_kx2ky2_t1_Ey = np.array(eigenvalues_kx2ky2_t1_Ey)

spins_kx2ky2_t0_Ey = np.array(spins_kx2ky2_t0_Ey)
spins_kx2ky2_t1_Ey = np.array(spins_kx2ky2_t1_Ey)
charges_kx2ky2_t0_Ey = np.array(charges_kx2ky2_t0_Ey)
charges_kx2ky2_t1_Ey = np.array(charges_kx2ky2_t1_Ey)
spin_diff_kx2ky2_t0_Ey = np.array(spin_diff_kx2ky2_t0_Ey)
spin_diff_kx2ky2_t1_Ey = np.array(spin_diff_kx2ky2_t1_Ey)
charge_diff_kx2ky2_t0_Ey = np.array(charge_diff_kx2ky2_t0_Ey)
charge_diff_kx2ky2_t1_Ey = np.array(charge_diff_kx2ky2_t1_Ey)
#%%
'''
Plot the resulting Ey variation
'''

fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
#orange = spin up, blue = spin down (separately for U=0 and U=0.15t, since their order can differ)
c0 = 'tab:orange' if spins_kx2ky2_t1_Ey[0, 0] > 0 else 'tab:blue'
c1 = 'tab:blue' if c0 == 'tab:orange' else 'tab:orange'
d0 = 'tab:orange' if spins_kx2ky2_t0_Ey[0, 0] > 0 else 'tab:blue'
d1 = 'tab:blue' if d0 == 'tab:orange' else 'tab:orange'
#plotting energies for theta = 0
ax.plot(Ey_vals, eigenvalues_kx2ky2_t0_Ey[:, 0], color=d0, linestyle='--')
ax.plot(Ey_vals, eigenvalues_kx2ky2_t0_Ey[:, 1], color=d1, linestyle='--')
ax.plot(Ey_vals, eigenvalues_kx2ky2_t1_Ey[:, 0], color=c0, linestyle='-')
ax.plot(Ey_vals, eigenvalues_kx2ky2_t1_Ey[:, 1], color=c1, linestyle='-')
ax.plot(Ey_vals, eigenvalues_kx2ky2_t0_Ey[:, 2], color='tab:green', linestyle='--')
ax.text(0.002, 0.00088, r'$\boldsymbol{\uparrow}$' if c1 == 'tab:orange' else r'$\boldsymbol{\downarrow}$', color=c1, fontsize=12)
ax.text(0.002, 0.00040, r'$\boldsymbol{\uparrow}$' if c0 == 'tab:orange' else r'$\boldsymbol{\downarrow}$', color=c0, fontsize=12)
ax.set_xlabel(r'$E_y\,[\frac{t}{|e|a}]$')
ax.set_ylabel(r'$E$')
ax.set_ylim(0, 0.001)
ax.set_yticks([0, Delta/2, Delta], labels=[r'$0$', r'$\Delta/2$', r'$\Delta$'])
ax.set_xlim(0, 0.018)
finish_report_plot(fig, ax, "ABS_spectrum_Ey_variation.pdf")

#plotting charges for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(Ey_vals, charges_kx2ky2_t0_Ey[:, 0], color=d0, linestyle='--')
ax.plot(Ey_vals, charges_kx2ky2_t0_Ey[:, 1], color=d1, linestyle='--')
ax.plot(Ey_vals, charges_kx2ky2_t1_Ey[:, 0], color=c0, linestyle='-')
ax.plot(Ey_vals, charges_kx2ky2_t1_Ey[:, 1], color=c1, linestyle='-')
ax.set_ylim(-0.15, 0.2)
ax.set_ylabel(r'$Q\,[e]$')
ax.set_xlabel(r'$E_y\,[\frac{t}{|e|a}]$')
ax.set_xlim(0, 0.018)
finish_report_plot(fig, ax, "ABS_charge_Ey_variation.pdf")

#plotting local spin differences for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(Ey_vals, spin_diff_kx2ky2_t0_Ey, color='tab:purple', linestyle='--')
ax.plot(Ey_vals, spin_diff_kx2ky2_t1_Ey, color='tab:purple', linestyle='-')
ax.set_xlabel(r'$E_y\,[\frac{t}{|e|a}]$')
ax.set_ylabel(r'$\delta S_z \, [\hbar/2]$')
ax.set_xlim(0, 0.018)
finish_report_plot(fig, ax, "ABS_spin_difference_Ey_variation.pdf")

#plotting the local charge differences for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(Ey_vals, charge_diff_kx2ky2_t0_Ey, color='tab:purple', linestyle='--')
ax.plot(Ey_vals, charge_diff_kx2ky2_t1_Ey, color='tab:purple', linestyle='-')
ax.set_ylim(0.0, 0.01)
ax.set_xlabel(r'$E_y\,[\frac{t}{|e|a}]$')
ax.set_ylabel(r'$\delta Q \,[e]$')
ax.set_xlim(0, 0.018)
finish_report_plot(fig, ax, "ABS_charge_difference_Ey_variation.pdf")
# %%
'''
Doing a variation of the chemical potential mu and looking at the ABS spectrum.
'''

#general parameters
t = 1.0
Delta = 1e-3*t
lam = 0.1
phi = np.pi/2 # this is about a maximum symmetry breaking
M = 1500
L = 80
W = 20
U = 0
Ey = 0.0

mu_vals = np.linspace(-4*t+0.035, -4*t+0.075, 42)

eigenvalues_kx2ky2_t0_mu = []
charges_kx2ky2_t0_mu = []
spins_kx2ky2_t0_mu = []
eigenstates_kx2ky2_t0_mu = []
spin_diff_kx2ky2_t0_mu = []
charge_diff_kx2ky2_t0_mu = []

eigenvalues_kx2ky2_t1_mu = []
charges_kx2ky2_t1_mu = []
spins_kx2ky2_t1_mu = []
eigenstates_kx2ky2_t1_mu = []
spin_diff_kx2ky2_t1_mu = []
charge_diff_kx2ky2_t1_mu = []


#first for theta=0
theta = 0
for mu in tqdm(mu_vals, desc="Calculating eigenvalues for theta=0"):
    U=0.0
    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W)

    eigenvalues_kx2ky2_t0_mu.append(eigenvalues)
    eigenstates_kx2ky2_t0_mu.append(eigenstates)
    spins_kx2ky2_t0_mu.append(total_spins)
    charges_kx2ky2_t0_mu.append(total_charges)
    spin_diff_kx2ky2_t0_mu.append(spin_diff)
    charge_diff_kx2ky2_t0_mu.append(charge_diff)

    #do the same for reduced transmission
    U = reflection_U

    eigenvalues, eigenstates, total_spins, total_charges, spin_diff, charge_diff = diagonalize_postprocess(t, mu, lam, theta, phi, Delta, Ey, U, M, L, W)

    eigenvalues_kx2ky2_t1_mu.append(eigenvalues)
    eigenstates_kx2ky2_t1_mu.append(eigenstates)
    spins_kx2ky2_t1_mu.append(total_spins)
    charges_kx2ky2_t1_mu.append(total_charges)
    spin_diff_kx2ky2_t1_mu.append(spin_diff)
    charge_diff_kx2ky2_t1_mu.append(charge_diff)

#%%
#make everything into numpy arrays
eigenvalues_kx2ky2_t0_mu = np.array(eigenvalues_kx2ky2_t0_mu)
eigenvalues_kx2ky2_t1_mu = np.array(eigenvalues_kx2ky2_t1_mu)

eigenstates_kx2ky2_t0_mu = np.array(eigenstates_kx2ky2_t0_mu)
eigenstates_kx2ky2_t1_mu = np.array(eigenstates_kx2ky2_t1_mu)

spins_kx2ky2_t0_mu = np.array(spins_kx2ky2_t0_mu)
spins_kx2ky2_t1_mu = np.array(spins_kx2ky2_t1_mu)
charges_kx2ky2_t0_mu = np.array(charges_kx2ky2_t0_mu)
charges_kx2ky2_t1_mu = np.array(charges_kx2ky2_t1_mu)

spin_diff_kx2ky2_t0_mu = np.array(spin_diff_kx2ky2_t0_mu)
spin_diff_kx2ky2_t1_mu = np.array(spin_diff_kx2ky2_t1_mu)

charge_diff_kx2ky2_t0_mu = np.array(charge_diff_kx2ky2_t0_mu)
charge_diff_kx2ky2_t1_mu = np.array(charge_diff_kx2ky2_t1_mu)
#%%
#tracking to have the same spin value throughout mu variation
for i in range(1, len(mu_vals)):
    #starting with t0
    last_spin = spins_kx2ky2_t0_mu[i-1, 0]
    current_spin = spins_kx2ky2_t0_mu[i, 0]
    if np.abs(current_spin - last_spin) > 0.5:
        #swap order of all the next eigenvalues, eigenstates, spins and charges
        eigenvalues_kx2ky2_t0_mu[i:, [0, 1]] = eigenvalues_kx2ky2_t0_mu[i:, [1, 0]]
        eigenstates_kx2ky2_t0_mu[i:, :, [0, 1]] = eigenstates_kx2ky2_t0_mu[i:, :, [1, 0]]
        spins_kx2ky2_t0_mu[i:, [0, 1]] = spins_kx2ky2_t0_mu[i:, [1, 0]]
        charges_kx2ky2_t0_mu[i:, [0, 1]] = charges_kx2ky2_t0_mu[i:, [1, 0]]
        print('changed! t0 at mu =', mu_vals[i])

    #then t1
    last_spin = spins_kx2ky2_t1_mu[i-1, 0]
    current_spin = spins_kx2ky2_t1_mu[i, 0]
    if np.abs(current_spin - last_spin) > 0.5:
        eigenvalues_kx2ky2_t1_mu[i:, [0, 1]] = eigenvalues_kx2ky2_t1_mu[i:, [1, 0]]
        eigenstates_kx2ky2_t1_mu[i:, :, [0, 1]] = eigenstates_kx2ky2_t1_mu[i:, :, [1, 0]]
        spins_kx2ky2_t1_mu[i:, [0, 1]] = spins_kx2ky2_t1_mu[i:, [1, 0]]
        charges_kx2ky2_t1_mu[i:, [0, 1]] = charges_kx2ky2_t1_mu[i:, [1, 0]]
        print('changed! t1 at mu =', mu_vals[i])


#%%
'''
Plotting the resulting mu variation
'''

fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")

#plotting energies for theta = 0
#plotting first for U=0
ax.plot(mu_vals, eigenvalues_kx2ky2_t0_mu[:, 0], color='tab:blue', linestyle='--')
ax.plot(mu_vals, eigenvalues_kx2ky2_t0_mu[:, 1], color='tab:orange', linestyle='--')
ax.plot(mu_vals, eigenvalues_kx2ky2_t0_mu[:, 2], color='tab:green', linestyle='--')
ax.plot(mu_vals, eigenvalues_kx2ky2_t0_mu[:, 3], color='tab:red', linestyle='--')
ax.plot(mu_vals, eigenvalues_kx2ky2_t1_mu[:, 0], color='tab:blue', linestyle='-')
ax.plot(mu_vals, eigenvalues_kx2ky2_t1_mu[:, 1], color='tab:orange', linestyle='-')
ax.plot(mu_vals, eigenvalues_kx2ky2_t1_mu[:, 2], color='tab:green', linestyle='-')
ax.plot(mu_vals, eigenvalues_kx2ky2_t1_mu[:, 3], color='tab:red', linestyle='-')
ax.text(-3.935, 0.00073, r'$\boldsymbol{\downarrow}$', color='tab:blue', fontsize=12)
ax.text(-3.935, 0.0004, r'$\boldsymbol{\uparrow}$', color='tab:orange', fontsize=12)
ax.set_xlabel(r'$\mu \,[t]$')
ax.set_ylabel(r'$E$')
ax.set_ylim(0, 0.001)
ax.set_yticks([0, Delta/2, Delta], labels=[r'$0$', r'$\Delta/2$', r'$\Delta$'])
ax.set_xlim(mu_vals[0], mu_vals[-1])
finish_report_plot(fig, ax, "ABS_spectrum_mu_variation.pdf")

#plotting charges for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(mu_vals, charges_kx2ky2_t0_mu[:, 0], color='tab:blue', linestyle='--')
ax.plot(mu_vals, charges_kx2ky2_t0_mu[:, 1], color='tab:orange', linestyle='--')
ax.plot(mu_vals, charges_kx2ky2_t1_mu[:, 0], color='tab:blue', linestyle='-')
ax.plot(mu_vals, charges_kx2ky2_t1_mu[:, 1], color='tab:orange', linestyle='-')
ax.set_ylim(-0.5, 0.5)
ax.set_xlabel(r'$\mu \,[t]$')
ax.set_ylabel(r'$Q\,[e]$')
ax.set_xlim(mu_vals[0], mu_vals[-1])
finish_report_plot(fig, ax, "ABS_charge_mu_variation.pdf")

#plotting local spin differences for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(mu_vals, spin_diff_kx2ky2_t0_mu, color='tab:purple', linestyle='--')
ax.plot(mu_vals, spin_diff_kx2ky2_t1_mu, color='tab:purple', linestyle='-')
ax.set_xlabel(r'$\mu \,[t]$')
ax.set_ylabel(r'$\delta S_z \, [\hbar/2]$')
ax.set_xlim(mu_vals[0], mu_vals[-1])
finish_report_plot(fig, ax, "ABS_spin_difference_mu_variation.pdf")

#plotting local charge differences for theta = 0
fig, ax = plt.subplots(figsize=(2.9, 1.93), layout="constrained")
ax.plot(mu_vals, charge_diff_kx2ky2_t0_mu, color='tab:purple', linestyle='--')
ax.plot(mu_vals, charge_diff_kx2ky2_t1_mu, color='tab:purple', linestyle='-')
ax.set_xlabel(r'$\mu \,[t]$')
ax.set_ylabel(r'$\delta Q \,[e]$')
ax.set_xlim(mu_vals[0], mu_vals[-1])
finish_report_plot(fig, ax, "ABS_charge_difference_mu_variation.pdf")
# %%
#common legend type
fig = plt.figure(figsize=(5.9, 0.25))
handles = [Line2D([0], [0], color='k', linestyle='-'),
           Line2D([0], [0], color='k', linestyle='--')]
labels = [r'$U=0.15t$', r'$U=0$']
fig.legend(handles, labels, loc='center', ncol=2, frameon=False, handlelength=2.5, columnspacing=2)
plt.savefig('./plots/AM_U_legend.pdf', format='pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()
# %%
