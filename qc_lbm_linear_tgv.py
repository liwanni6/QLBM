import numpy as np
import qiskit
from qiskit import QuantumCircuit, QuantumRegister
import qiskit_aer
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator
from qiskit.circuit.library import HGate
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
    

    def InitialEncoding(self, flat: np.ndarray) -> tuple[float, QuantumCircuit]:
        scale = np.linalg.norm(flat)
        q_f = QuantumRegister(self.num_qubit_f, 'f')
        q_x = QuantumRegister(ceil(np.log2(self.nx)), 'x')
        q_y = QuantumRegister(ceil(np.log2(self.ny)), 'y')
        q_a = QuantumRegister(self.num_qubit_ancilla, 'a')
        qc = QuantumCircuit(q_f, q_x, q_y, q_a)
        qc.reset(q_a)
        if scale > 0:
            qc.initialize(flat / scale, list(q_f) + list(q_x) + list(q_y))
        qc.barrier()
        return scale, qc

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

class QcLbmD2Q9TGV(QcLbm):
    def __init__(self, dx=1.0):
        self.dx = float(dx)
        self.dim = 2
        self.nq = 9
        self.cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
        self.cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
        self.wi = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
        self.num_qubit_f = 4
        self.num_max_variables = 16
        self.num_qubit_ancilla = 1
        self.macro_index = 9
        self.src_index = 10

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
    
    def FlattenInitialField(self, initial_field: np.ndarray) -> np.ndarray:
        if initial_field.ndim != 3 or initial_field.shape[-1] != self.nq:
            raise ValueError("Expected an array of shape (ny, nx, 9).")
        self.ny, self.nx = initial_field.shape[:2]
        field = np.zeros((self.ny, self.nx, self.num_max_variables))
        field[..., :self.nq] = initial_field
        return field.ravel()

    def ComputeMacro(self, flat):
        return flat.reshape(self.ny, self.nx, self.num_max_variables)[..., :self.nq].sum(axis=-1)

    def PrepareMacroSlots(self, macro, flat):
        field = flat.reshape(self.ny, self.nx, self.num_max_variables)
        field[..., self.macro_index] = macro
        field[..., self.src_index] = 0.0

    def ComputePoissonResidual(self,phi: np.ndarray,vor: np.ndarray) -> tuple[float, float, np.ndarray]:

        if phi.shape != (self.ny, self.nx):
            raise ValueError(f"phi shape must be {(self.ny, self.nx)}")
        
        if vor.shape != (self.ny, self.nx):
            raise ValueError(f"vor shape must be {(self.ny, self.nx)}")

        weighted_sum = np.zeros_like(phi)

        for q in range(self.nq):
            shifted = np.roll(
                np.roll(phi,self.cy[q],axis=0),
                self.cx[q],
                axis=1
            )
            weighted_sum += (self.wi[q] * shifted)

        laplacian_phi = (6.0* (weighted_sum - phi)/ self.dx**2)

        residual = laplacian_phi + vor
        residual_rms = np.sqrt(np.mean(residual**2))
        residual_max = np.max(np.abs(residual))

        return (residual_rms,residual_max,residual)

    def ComputeVelocityFromPhi(self,phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        if phi.shape != (self.ny, self.nx):
                raise ValueError(
                    f"phi shape must be {(self.ny, self.nx)}, "
                    f"got {phi.shape}"
                )

        u = (np.roll(phi, -1, axis=0)- np.roll(phi, 1, axis=0)) / (2.0 * self.dx)
        v = -(np.roll(phi, -1, axis=1)- np.roll(phi, 1, axis=1)) / (2.0 * self.dx)

        return u, v

    def ComputeCollisionMatrix(self, omega, u, v, advect=True):
        size = self.nx * self.ny * self.num_max_variables
        matrix = np.zeros((size, size))
        for j in range(self.ny):
            for i in range(self.nx):
                node = (j * self.nx + i) * self.num_max_variables
                for q in range(self.nq):
                    cu = 3.0 * (self.cx[q] * u[j, i] + self.cy[q] * v[j, i]) if advect else 0.0
                    matrix[node + q, node + q] = 1.0 - omega
                    matrix[node + q, node + self.macro_index] = omega * self.wi[q] * (1.0 + cu)
        return matrix

    def AddPhiSourceTerm(self, vor, matrix, fp_real, omega_phi=1.0):
        if vor.shape != (self.ny, self.nx):
            raise ValueError(f"Expected vorticity shape {(self.ny, self.nx)}.")
        if omega_phi <= 0.0:
            raise ValueError("omega_phi must be greater than zero.")
        fp_real.reshape(self.ny, self.nx, self.num_max_variables)[..., self.src_index] = vor
        source_coeff = ((1.0 / omega_phi - 0.5) / 3.0) * self.dx**2
        for node in range(0, fp_real.size, self.num_max_variables):
            matrix[node:node + self.nq, node + self.src_index] = source_coeff * self.wi

    def ClearAuxiliarySlots(self, flat):
        flat.reshape(self.ny, self.nx, self.num_max_variables)[..., self.nq:] = 0.0
        return flat

    def Stream(self, qc: QuantumCircuit) -> None:
        for iq in range(1, self.nq):
            self.FlipCorrespondingQubitForIq(0, self.num_qubit_f, iq, qc)
            for reg, component in enumerate((self.cx[iq], self.cy[iq]), start=1):
                if component == 1:
                    self.PositiveShift(reg, 0, qc)
                elif component == -1:
                    self.NegativeShift(reg, 0, qc)
            self.FlipCorrespondingQubitForIq(0, self.num_qubit_f, iq, qc)
            qc.barrier()
