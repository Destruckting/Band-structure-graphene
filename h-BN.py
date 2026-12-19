"""Tight binding method for h-BN

Using the code for graphene made in graophene.py,
we will determine the band structure of
hexagonal Boron Nitride using the same code

Dylan Assinner (dylan.assinner@student.uantwerpen.be) and
Ella Bernaerts (ella.bernaerts@student.uantwerpen.be)

last updated: 2026-12-3
"""

from collections import namedtuple
from graphene import MaterialTwoDim, SolverTwoDimensions, Visualizer
import matplotlib.pyplot as plt
import numpy as np
from termcolor import colored

class BoronNitride(MaterialTwoDim):
    """Class containing the necessary data to solve the band structure
        of boron nitride using the 2s and all 2p orbitals.
        """

    def __init__(self, *, energy2sB, energy2sN, energy2pN,
                 hss, hspx, hspy, hpxs, hpys, hpxpx, hpxpy, hpypx, hpypy,
                 sss, sspx, sspy, spxs, spys, spxpx, spxpy, spypx, spypy,
                 **kwargs):
        """Initialize the Graphene class."""
        super().__init__(**kwargs)
        self.esB = energy2sB
        self.esN = energy2sN
        self.epN = energy2pN
        self.hss = hss
        self.hspx = hspx
        self.hspy = hspy
        self.hpxs = hpxs
        self.hpys = hpys
        self.hpxpx = hpxpx
        self.hpxpy = hpxpy
        self.hpypx = hpypx
        self.hpypy = hpypy
        self.sss = sss
        self.sspx = sspx
        self.sspy = sspy
        self.spxs = spxs
        self.spys = spys
        self.spxpx = spxpx
        self.spxpy = spxpy
        self.spypx = spypx
        self.spypy = spypy

    #region properties and input protection

    #endregion

    def hamiltonian(self, kxa, kya):
        """Hamiltonian matrix."""
        H = np.zeros([8, 8], dtype=complex)
        H[0, 0] = self.esB
        H[1, 1] = self.ep
        H[2, 2] = self.ep
        H[3, 3] = self.ep
        H[4, 4] = self.esN
        H[5, 5] = self.epN
        H[6, 6] = self.epN
        H[7, 7] = self.epN
        H[0, 4] = self.hss * (np.exp(1j * kxa / np.sqrt(3)) + 2 *
                              np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                              np.cos(kya / 2))
        H[0, 5] = self.hspx * (-np.exp(1j * kxa / np.sqrt(3)) +
                              np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                              np.cos(kya / 2))
        H[0, 6] = (self.hspy * -1j * np.sqrt(3) *
                   np.exp(-1 * 1j * kxa / (2 * np.sqrt(3))) * np.sin(kya / 2))
        H[1, 4] = -self.hspx * (-np.exp(1j * kxa / np.sqrt(3)) +
                              np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                              np.cos(kya / 2))
        H[1, 5] = (-self.hsigma * np.exp(1j * kxa / np.sqrt(3)) +
                   (-self.hsigma / 2 + 3 * self.t / 2) *
                   np.exp(-1j * kxa / (2 * np.sqrt(3))) * np.cos(kya / 2))
        H[1, 6] = (1j * (np.sqrt(3) / 2) * (self.hsigma + self.t) *
                   np.exp(-1j * kxa / (2 * np.sqrt(3))) * np.sin(kya / 2))
        H[2, 4] = -H[0, 6]
        H[2, 5] = H[1, 6]
        H[2, 6] = (self.t * np.exp(1j * kxa / np.sqrt(3)) +
                   (-3 * self.hsigma / 2 + self.t / 2) *
                   np.exp(-1j * kxa / (2 * np.sqrt(3))) * np.cos(kya / 2))
        H[3, 7] = self.t * (np.exp(1j * kxa / np.sqrt(3)) + 2 *
                            np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                            np.cos(kya / 2))
        for row in range(4, 8):
            for column in range(0, 4):
                H[row, column] = np.conjugate(H[row - 4, column + 4])
        return H

    def overlap_matrix(self, kxa, kya):
        """Overlap matrix."""
        S = np.zeros([8, 8], dtype=complex)
        for index in range(8):
            S[index, index] = 1
        S[0, 4] = self.sss * (np.exp(1j * kxa / np.sqrt(3)) + 2 *
                              np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                              np.cos(kya / 2))
        S[0, 5] = self.ssp * (-np.exp(1j * kxa / np.sqrt(3)) +
                              np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                              np.cos(kya / 2))
        S[0, 6] = (self.ssp * -1j * np.sqrt(3) *
                   np.exp(-1 * 1j * kxa / (2 * np.sqrt(3))) * np.sin(kya / 2))
        S[1, 4] = -S[0, 5]
        S[1, 5] = (-self.ssigma * np.exp(1j * kxa / np.sqrt(3)) +
                   (-self.ssigma / 2 + 3 * self.s / 2) *
                   np.exp(-1j * kxa / (2 * np.sqrt(3))) * np.cos(kya / 2))
        S[1, 6] = (1j * (np.sqrt(3) / 2) * (self.ssigma + self.s) *
                   np.exp(-1j * kxa / (2 * np.sqrt(3))) * np.sin(kya / 2))
        S[2, 4] = -S[0, 6]
        S[2, 5] = S[1, 6]
        S[2, 6] = (self.s * np.exp(1j * kxa / np.sqrt(3)) +
                   (-3 * self.ssigma / 2 + self.s / 2) *
                   np.exp(-1j * kxa / (2 * np.sqrt(3))) * np.cos(kya / 2))
        S[3, 7] = self.s * (np.exp(1j * kxa / np.sqrt(3)) +
                            2 * np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                            np.cos(kya / 2))
        for row in range(4, 8):
            for column in range(0, 4):
                S[row, column] = np.conjugate(S[row - 4, column + 4])
        return S

    def brilluin_zone(self):
        """Construct the values of the Brilluin zone as two vectors."""
        kxa = np.linspace(-2 * np.pi / np.sqrt(3), 2 * np.pi / np.sqrt(3), self.amount)
        kya = np.linspace(-4 * np.pi / 3, 4 * np.pi / 3, self.amount)
        bz = namedtuple("brilluin_zone", "kxa, kya")
        brilzone = bz(kxa, kya)
        return brilzone

    def high_symmetry_points(self):
        """Save the high symmetry points in a named tuple."""
        highsimpoint = namedtuple('high_simmetry_coordinates', 'x, y')
        gamma = highsimpoint(0, 0)
        corner = highsimpoint(2 * np.pi / np.sqrt(3), 2 * np.pi / 3)
        mid = highsimpoint(2 * np.pi / np.sqrt(3), 0)
        highsim = namedtuple('high_symmetry_positions', 'gamma, K, M')
        return highsim(gamma, corner, mid)

if __name__=="__main__":
    hBN = BoronNitride(energy2s=-8.868, energy2p=0, hss=-6.769, Sss=0.212,
                        hsp=-5.580, Ssp=0.102, hsig=-5.037, Ssig=0.146,
                        s=0.129, t=-3.033, amount=500)
    hBN_solver = SolverTwoDimensions(hBN)
    hBN_plotter = Visualizer(hBN_solver)
    axes = hBN_plotter.highsym_bs()
    axes.set_title(r'Brilluin zone Graphene (2s, 2p$_x$, 2p$_y$, 2p$_z$)'
                   r' for high symmetry points', fontsize=16)
    hBN_plotter.fermi_level_2D(axes)
    axes3D = hBN_plotter.clipped_plotter()
    axes3D.set_title(r'Brilluin zone Graphene (2s, 2p$_x$, 2p$_y$, 2p$_z$)'
                     r' for high symmetry points', fontsize=16)
    hBN_plotter.fermi_level_3D(axes3D)
    # hBN_plotter.plotter_highsympoints(axes3D, linecolor='maroon',
    #                                   labelcolor='red')
    # hBN_plotter.DOShighsymmetry(axes)
    # hBN_plotter.DOS(axes3D)
    plt.show()
