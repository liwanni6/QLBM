import numpy as np
import qiskit
from qiskit import QuantumCircuit, QuantumRegister
import qiskit_aer
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator
from qiskit.circuit.library import HGate, XGate
from enum import Enum
from math import ceil

kCs = 1. / np.sqrt(3.)
kEps = 1e-8

class IqDir(Enum):
    x_neg = 0
    x_pos = 1
    y_neg = 2
    y_pos = 3
    z_neg = 4
    z_pos = 5

class BoundaryType(Enum):
    x_min = 0
    x_max = 1
    y_min = 2
    y_max = 3
    z_min = 4
    z_max = 5

class QcLbm:
    dim = None
    nq = None
    cx = None
    cy = None
    cz = None
    wi = None
    nx = 1
    ny = 1
    nz = 1
    omegav = None

    num_qubit_f = None
    num_qubit_ancilla = 1
    num_max_variables = None

    def FlattenInitialField(self, initial_field: np.ndarray) -> np.ndarray:
        pass
    @staticmethod
    def GetIqBasedOnDirection(dir: IqDir) -> np.ndarray:
        pass
    def ReplacePeriodicVariablesForCollisionMatrix(self, boundary_type: BoundaryType,\
        replacement_matrix: np.ndarray, collision_matrix: np.ndarray):
        pass
    def SetBounceBackBoundaryForCollisionMatrixvor(self, boundary_type: BoundaryType, index_vor: int, uw: float,\
        phi_field: np.ndarray, boundary_matrix : np.ndarray, collision_matrix: np.ndarray, initial_field_flattened: np.ndarray):
        pass
    def SetBounceBackBoundaryForCollisionMatrixphi(self, boundary_type: BoundaryType, index_phi: int, uw: float,\
        boundary_matrix : np.ndarray, collision_matrix: np.ndarray, initial_field_flattened: np.ndarray):
        pass
    def ComputeCollisionMatrix(self, omega: float) -> np.ndarray:
        pass
    def AddVorForceTerm(self, phi_index: int, phi_field: np.ndarray, collision_matrix: np.ndarray, initial_field_flattened: np.ndarray):
        pass
    def AddPhiForceTerm(self, vor_index: int, vor_field: np.ndarray, collision_matrix: np.ndarray, initial_field_flattened: np.ndarray):
        pass
    def GetLatticeVelocities(self) -> np.ndarray:
        pass
    def InitialEncoding(self, initial_field_flattened: np.ndarray) -> tuple[float, QuantumCircuit]:
        normalize_scale = np.linalg.norm(initial_field_flattened)
        initial_field_normalized = initial_field_flattened / normalize_scale
        
        q_coordinates = []        
        q_coordinates.append(QuantumRegister(ceil(np.log2(self.nx)), 'x'))
        if self.dim >= 2:
            q_coordinates.append(QuantumRegister(ceil(np.log2(self.ny)), 'y'))
        if self.dim == 3:
            q_coordinates.append(QuantumRegister(ceil(np.log2(self.nz)), 'z'))

        q_f = QuantumRegister(self.num_qubit_f, 'f')
        q_ancilla = QuantumRegister(self.num_qubit_ancilla, 'a')
        
        qc = QuantumCircuit(q_f, *q_coordinates, q_ancilla)
        qc.reset(q_ancilla)
        coordinate_qubits = [q for reg in q_coordinates for q in reg]
        initial_qubits = list(q_f) + coordinate_qubits
        qc.initialize(initial_field_normalized, initial_qubits)
        qc.barrier()

        return normalize_scale, qc

    @staticmethod
    def PositiveShift(reg_i_dim: int, reg_index_q: int, qc: QuantumCircuit):
        f_qubits = list(qc.qregs[reg_index_q])
        reg = qc.qregs[reg_i_dim]
        for i in reversed(range(len(reg))):
            target = reg[i]
            controls = list(reg[:i]) + f_qubits
            qc.mcx(controls, target)

    @staticmethod
    def NegativeShift(reg_i_dim: int, reg_index_q: int, qc: QuantumCircuit):
        f_qubits = list(qc.qregs[reg_index_q])
        reg = qc.qregs[reg_i_dim]
        for i in range(len(reg)):
            target = reg[i]
            controls = list(reg[:i]) + f_qubits
            qc.mcx(controls, target)
    @staticmethod
    def CovertIntToBinary(num: int, num_qubit: int) -> list:
        binary = []
        for i in range(num_qubit):
            binary.append((num >> i) & 1)
        return binary
    
    def FlipCorrespondingQubitForIq(self, reg_index_q: int, num_qubits_for_nq: int, iq: int, qc: QuantumCircuit) -> None:
        qubits_iq = self.CovertIntToBinary(iq, num_qubits_for_nq)
        for idx, bit in enumerate(qubits_iq):
            if bit == 0:
                qc.x(qc.qregs[reg_index_q][idx])

    def Stream(self, qc: QuantumCircuit) -> None:
        lattice_velocity = self.GetLatticeVelocities()

        for iq in range(1, self.nq):
            self.FlipCorrespondingQubitForIq(0, self.num_qubit_f, iq, qc)
            velocity_set = lattice_velocity[:, iq]
            for i_dim in range(0, self.dim):
                if velocity_set[i_dim] == 1:
                    self.PositiveShift(i_dim + 1, 0, qc)
                elif velocity_set[i_dim] == -1:
                    self.NegativeShift(i_dim + 1, 0, qc)
            self.FlipCorrespondingQubitForIq(0, self.num_qubit_f, iq, qc)
            qc.barrier()

    @staticmethod
    def MatrixMultiplier(collision_matrix: np.ndarray, qc: QuantumCircuit) -> float:
        shape = collision_matrix.shape
        if (shape[0] != shape[1]):
            raise ValueError("Collision matrix must be square.")
        num_elements = shape[0]
        num_qubit = int(np.ceil(np.log2(num_elements)))
        num_offset = 2**num_qubit - num_elements
    
        U, Sigma_tri, Vh = np.linalg.svd(collision_matrix)
        max_sigma = np.max(Sigma_tri)
        Sigma = Sigma_tri/ max_sigma

        Vh_ext = np.eye(2**num_qubit, dtype=complex)
        Vh_ext[:shape[0], :shape[1]] = Vh
        U_ext = np.eye(2**num_qubit, dtype=complex)
        U_ext[:shape[1], :shape[0]] = U

        B1 = np.pad (Sigma + 1j * np.sqrt(1 - np.square(Sigma)), (0, num_offset), mode='constant', constant_values=1)
        B2 = np.pad (Sigma - 1j * np.sqrt(1 - np.square(Sigma)), (0, num_offset), mode='constant', constant_values=1)
        
        q_f = next(reg for reg in qc.qregs if reg.name == 'f')
        q_ancilla = next(reg for reg in qc.qregs if reg.name == 'a')
        coordinate_qubits = []
        for reg_name in ['x', 'y', 'z']:
            reg = next((reg for reg in qc.qregs if reg.name == reg_name), None)
            if reg is not None:
                coordinate_qubits.extend(list(reg))
        q_v = list(q_f) + coordinate_qubits

        qc.append(Operator(Vh_ext), q_v[:])
        qc.h(q_ancilla[0])
        for i in range(2**num_qubit):
            binary = format(i, f'0{num_qubit}b')
            for j, bit in enumerate(reversed(binary)):
                if bit == '0':
                    qc.x(q_v[j])
            theta1 = np.angle(B1[i])
            qc.x(q_ancilla[0])
            qc.mcp(theta1, q_v[:], q_ancilla[0])
            qc.x(q_ancilla[0])
            theta2 = np.angle(B2[i])
            qc.mcp(theta2, q_v[:], q_ancilla[0])
            for j, bit in enumerate(reversed(binary)):
                if bit == '0':
                    qc.x(q_v[j])
        qc.h(q_ancilla[0])

        qc.append(Operator(U_ext), q_v[:])

        qc.barrier()
        return max_sigma


class QcLbmD2Q5TGV (QcLbm):
    def __init__(self, dt=1.0):
        self.dt = dt
        self.dim = 2
        self.nq = 9
        self.cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
        self.cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
        self.wi = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])  

        self.cs = 1.0 / np.sqrt(3.0)

        self.num_qubit_f = int(np.ceil(np.log2(self.nq)))
        self.num_max_variables = 2**self.num_qubit_f

    def GetLatticeVelocities(self) -> np.ndarray:
        return np.array([self.cx, self.cy])

    @staticmethod
    def GetIqBasedOnDirection(dir: IqDir) -> np.ndarray:
        
        if dir == IqDir.x_neg:
            return np.array([3, 6, 7])
        elif dir == IqDir.x_pos:
            return np.array([1, 5, 8])
        elif dir == IqDir.y_neg:
            return np.array([4, 7, 8])
        elif dir == IqDir.y_pos:
            return np.array([2, 5, 6])       
        else:
            raise ValueError("Invalid direction.")
    
    def ComputeCollisionMatrix(self, omeg: float, phi_field: np.ndarray) -> np.ndarray:
        collision_matrix = np.zeros((self.num_max_variables*self.nx*self.ny, self.num_max_variables*self.nx*self.ny))
        if omeg != 1:
            phi = np.reshape(phi_field, (self.ny, self.nx, self.num_max_variables))[:, :, :self.nq].sum(axis=2)
        for j in range(self.ny):
            for i in range(self.nx):
                node_index = j * self.nx * self.num_max_variables + i * self.num_max_variables
                if omeg != 1:
                    ux = 0.0
                    uy = 0.0
                    for kq in range(self.nq):
                        new_i = (i + self.cx[kq]) % self.nx
                        new_j = (j + self.cy[kq]) % self.ny
                        ux += 3.0 * self.wi[kq] * phi[new_j, new_i] * self.cy[kq] / self.dt
                        uy -= 3.0 * self.wi[kq] * phi[new_j, new_i] * self.cx[kq] / self.dt
                for jq in range(self.nq):
                    for iq in range(self.nq):
                        if omeg != 1:
                            cu = 3.0 * (self.cx[jq] * ux + self.cy[jq] * uy)
                            collision_matrix[node_index + jq, node_index + iq] = omeg * self.wi[jq] * (1.0 + cu)
                        else:
                            collision_matrix[node_index + jq, node_index + iq] = self.wi[jq]
                        if jq == iq:
                            collision_matrix[node_index + jq, node_index + iq] += (1.0 - omeg)
        return collision_matrix

    def AddphiForceTerm(self, vor_field: np.ndarray, vor_index: int, collision_matrix: np.ndarray, 
                       initial_field_flattened: np.ndarray):
        if (vor_index < 0) or (vor_index >= self.num_max_variables):
            raise ValueError("Force index is out of range.")
        
        for j in range(self.ny):
            for i in range(self.nx):
                node_index = j * self.nx * self.num_max_variables + i * self.num_max_variables        
                vor_term = 0.0
                for iq in range(self.nq):
                    vor_term += vor_field[node_index + iq]                      

                initial_field_flattened[node_index + vor_index] = vor_term              
    
                for iq in range(self.nq):
                    collision_matrix[node_index + iq, node_index + vor_index] = self.dt**2 * self.wi[iq]/6.
                collision_matrix[node_index + vor_index, node_index + vor_index] = 1                 


    def FlattenInitialField(self, initial_field: np.ndarray) -> np.ndarray:
        shape = initial_field.shape
        if initial_field.ndim != self.dim + 1:
            raise ValueError(f"Initial field must be {self.dim + 1}D array for {self.dim}D simulation.")
        if shape[-1] > self.num_max_variables:
            raise ValueError(f"Initial field must have at most {self.num_max_variables} variables (2**nq).")
        self.ny, self.nx = shape[:2]
        initial_field_flattened = np.zeros((self.num_max_variables*self.nx*self.ny))
        for iy in range(self.ny):
            for ix in range(self.nx):
                node_index = iy * self.nx * self.num_max_variables + ix * self.num_max_variables
                initial_field_flattened[node_index:node_index + shape[-1]] = initial_field[iy, ix, :]
        return initial_field_flattened

def periodic_plot_field(field: np.ndarray) -> np.ndarray:
    return np.pad(field, ((0, 1), (0, 1)), mode="wrap")
