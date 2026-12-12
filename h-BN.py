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

    def __init__(self, *, energy2s, hss, Sss, hsp, Ssp, hsig, Ssig, **kwargs):
        """Initialize the Graphene class."""
        super().__init__(**kwargs)
        self.hsigma = hsig
        self.hss = hss
        self.hsp = hsp
        self.es = energy2s
        self.sss = Sss
        self.ssp = Ssp
        self.ssigma = Ssig
        # might look into dataclasses to lower amount of instance attributes

    @property
    def hsigma(self):
        """H_sigma property."""
        return self._hsigma

    @hsigma.setter
    def hsigma(self, newhsigma):
        """H_sigma setter."""
        if not isinstance(newhsigma, (float, int)):
            raise TypeError(colored('Hsigma must be a '
                                    'float or integer', 'red'))
        self._hsigma = newhsigma

    @property
    def hss(self):
        """Hss property."""
        return self._hss

    @hss.setter
    def hss(self, newhss):
        """Hss setter."""
        if not isinstance(newhss, (float, int)):
            raise TypeError(colored('Hss must be a '
                                    'float or integer', 'red'))
        self._hss = newhss

    @property
    def hsp(self):
        """Hsp property."""
        return self._hsp

    @hsp.setter
    def hsp(self, newhsp):
        """Hsp setter."""
        if not isinstance(newhsp, (float, int)):
            raise TypeError(colored('Hsp must be a '
                                    'float or integer', 'red'))
        self._hsp = newhsp

    @property
    def es(self):
        """Energy_2s property."""
        return self._es

    @es.setter
    def es(self, newes):
        """Energy_2s setter."""
        if not isinstance(newes, (float, int)):
            raise TypeError(colored('Es must be a '
                                    'float or integer', 'red'))
        self._es = newes

    @property
    def sss(self):
        """Sss property."""
        return self._sss

    @sss.setter
    def sss(self, newsss):
        """Sss setter."""
        if not isinstance(newsss, (float, int)):
            raise TypeError(colored('Sss must be a '
                                    'float or integer', 'red'))
        self._sss = newsss

    @property
    def ssp(self):
        """Ssp property."""
        return self._ssp

    @ssp.setter
    def ssp(self, newssp):
        """Ssp setter."""
        if not isinstance(newssp, (float, int)):
            raise TypeError(colored('Ssp must be a '
                                    'float or integer', 'red'))
        self._ssp = newssp

    @property
    def ssigma(self):
        """Ssigma property."""
        return self._ssigma

    @ssigma.setter
    def ssigma(self, newssigma):
        """Ssigma setter."""
        if not isinstance(newssigma, (float, int)):
            raise TypeError(colored('ssigma must be a '
                                    'float or integer', 'red'))
        self._ssigma = newssigma

    def hamiltonian(self, kxa, kya):
        """Hamiltonian matrix."""
        H = np.zeros([8, 8], dtype=complex)
        H[0, 0] = self.es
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
        H[0, 5] = self.hsp * (-np.exp(1j * kxa / np.sqrt(3)) +
                              np.exp(-1j * kxa / (2 * np.sqrt(3))) *
                              np.cos(kya / 2))
        H[0, 6] = (self.hsp * -1j * np.sqrt(3) *
                   np.exp(-1 * 1j * kxa / (2 * np.sqrt(3))) * np.sin(kya / 2))
        H[1, 4] = -H[0, 5]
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
    hBN = Graphene(energy2s=-8.868, energy2p=0, hss=-6.769, Sss=0.212,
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
