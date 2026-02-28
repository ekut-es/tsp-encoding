import qiskit as qk
import numpy as np
from itertools import product, combinations

from QAOA_TSP_PhaseUndirected import CRSwapN, QAOA_TSP_PhaseUndirected

class QAOA_TSP_PhaseUndirectedNoFactors(QAOA_TSP_PhaseUndirected):

    def build_mixer(self, beta : qk.circuit.Parameter):
        if self.n == 4:
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (1, 2))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (0, 1))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (0, 2))
        elif self.n == 5:
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (3, 1, 2, 4))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (0, 1, 4, 5))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (1, 2, 3, 4))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (4, 0, 1, 5))
        elif self.n == 6:
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (3, 6, 2, 5, 4, 1))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (1, 2, 4, 5, 8, 9))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (0, 6, 1, 8, 2, 9))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (0, 1, 6, 8, 5, 7))
            self.circuit.append(CRSwapN((beta)*np.pi, self.n-3), (2, 3, 5, 6, 7, 8))