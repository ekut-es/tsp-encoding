import qiskit as qk
import numpy as np
from itertools import product, combinations

from QAOA_TSP import QAOA_TSP

def get_swap_tuples(n):
    swap_tuples = []
    qubit_map = {qubit : edge for qubit, edge in enumerate(combinations(range(1, n), 2))}
    for qubit in range(len(qubit_map)):
        edge = qubit_map[qubit]
        pairs = []
        for i in range(1, n):
            if i not in edge:
                for q, e in qubit_map.items():
                    if i in e and (edge[0] in e or edge[1] in e):
                        pairs.append(q)
        swap_tuples.append((qubit, *pairs))
    return swap_tuples

def CRSwapN(theta, n_swaps):
    gate = qk.QuantumCircuit(n_swaps*2)
    for i in range(n_swaps):
        swap1 = i*2
        swap2 = swap1 + 1
        gate.cx(swap1, swap2)
        gate.ch(swap2, swap1)
    
    for i in range(n_swaps - 1):
        gate.cx(i*2, (n_swaps - 1)*2)

    gate.rz(theta, (n_swaps - 1)*2)

    for i in range(n_swaps - 1):
        gate.cx(i*2, (n_swaps - 1)*2)

    for i in range(n_swaps):
        swap1 = i*2
        swap2 = swap1 + 1
        gate.ch(swap2, swap1)
        gate.cx(swap1, swap2)

    return gate.to_gate()

class QAOA_TSP_PhaseUndirected(QAOA_TSP):
      
    def build_state_preparation(self):
        i = 0
        a = self.n - 2
        while i < self.number_of_qubits:
            self.circuit.x(i)
            i += a
            a -= 1

    def get_number_of_qubits(self) -> int:
        return (self.n-1)*(self.n-2) // 2
    
    def build_phase_separator(self, gamma : qk.circuit.Parameter):
        for qubit, edge in enumerate(combinations(range(1, self.n), 2)):
            self.circuit.p(2 * gamma * (self.matrix[edge[0]][edge[1]] - (self.n-4)*(self.matrix[0][edge[0]]/(self.n-2)) - (self.n-4)*(self.matrix[0][edge[1]]/(self.n-2))), qubit)
            self.circuit.x(qubit)
            self.circuit.p(2 * gamma * (2*self.matrix[0][edge[0]]/(self.n-2) + 2*self.matrix[0][edge[1]]/(self.n-2)), qubit)
            self.circuit.x(qubit)

    def build_mixer(self, beta : qk.circuit.Parameter):
        if self.n == 4:
            self.circuit.append(CRSwapN((2/2*beta*15 + 1)*np.pi, self.n-3), (1, 2))
            self.circuit.append(CRSwapN((2/3*beta*15 + 1)*np.pi, self.n-3), (0, 1))
            self.circuit.append(CRSwapN((2/5*beta*15 + 1)*np.pi, self.n-3), (0, 2))
        elif self.n == 5:
            self.circuit.append(CRSwapN((2/2*beta*105 + 1)*np.pi, self.n-3), (3, 1, 2, 4))
            self.circuit.append(CRSwapN((2/3*beta*105 + 1)*np.pi, self.n-3), (0, 1, 4, 5))
            self.circuit.append(CRSwapN((2/5*beta*105 + 1)*np.pi, self.n-3), (1, 2, 3, 4))
            self.circuit.append(CRSwapN((2/7*beta*105 + 1)*np.pi, self.n-3), (4, 0, 1, 5))
        elif self.n == 6:
            self.circuit.append(CRSwapN((2/2*beta*1155 + 1)*np.pi, self.n-3), (3, 6, 2, 5, 4, 1))
            self.circuit.append(CRSwapN((2/3*beta*1155 + 1)*np.pi, self.n-3), (1, 2, 4, 5, 8, 9))
            self.circuit.append(CRSwapN((2/5*beta*1155 + 1)*np.pi, self.n-3), (0, 6, 1, 8, 2, 9))
            self.circuit.append(CRSwapN((2/7*beta*1155 + 1)*np.pi, self.n-3), (0, 1, 6, 8, 5, 7))
            self.circuit.append(CRSwapN((2/11*beta*1155 + 1)*np.pi, self.n-3), (2, 3, 5, 6, 7, 8))

    def compute_path_length(self, string : str) -> float:
        value = 0
        for bit, edge in enumerate(combinations(range(1, self.n), 2)):
            bit_value = string[bit]
            if bit_value == "0":
                value += 2 * self.adj_matrix[edge[0]][0]/(self.n-2)
                value += 2 * self.adj_matrix[0][edge[1]]/(self.n-2)
            else:
                value -= (self.n-4)*(self.adj_matrix[0][edge[0]]/(self.n-2))
                value -= (self.n-4)*(self.adj_matrix[0][edge[1]]/(self.n-2))
                value += self.adj_matrix[edge[0]][edge[1]]
        return value
    
    def bind_matrix(self, adj_matrix : np.ndarray):
        assert (self.circuit is not None), "Circuit needs to be built first"
        adj_matrix_norm = adj_matrix/(np.max(adj_matrix)*self.n)
        params_matrix = {self.matrix[i][j]: adj_matrix_norm[i,j] for i, j in product(range(self.n), range(self.n)) if i < j}
        self.matrix_bound = self.circuit.assign_parameters(params_matrix)
        self.adj_matrix = adj_matrix
    
    def compute_expectation(self, counts : dict, shots : int) -> float:
        sum_count = 0
        for string, count in counts.items():
            sum_count += self.compute_path_length(string)*count

        return sum_count/shots
    
    def path_from_string(self, string : str) -> tuple:
        edges = set()
        last_nodes = set()
        # Bit -> edge mapping
        for bit, edge in enumerate(combinations(range(1, self.n), 2)):
            if string[bit] == "1":
                edges.add(edge)
                # Which nodes have only 1 adjacent edge?
                for node in edge:
                    if node in last_nodes:
                        last_nodes.remove(node)
                    else:
                        last_nodes.add(node)

        path = (last_nodes.pop(), )
        # Reconstruct the path from its tail end
        while edges:
            for edge in edges:
                if edge[0] == path[0]:
                    path = (edge[1], ) + path
                    edges.remove(edge)
                    break
                if edge[1] == path[0]:
                    path = (edge[0], ) + path
                    edges.remove(edge)
                    break

        return path + (0, )