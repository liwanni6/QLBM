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
dt =2 * np.pi /64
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
    def __init__(self, dx=dt):
        self.dt = float(dx)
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
        for j in range(self.ny):
            for i in range(self.nx):
                node_index = j * self.nx * self.num_max_variables + i * self.num_max_variables   
                
                for jq in range(self.nq):            
                    if omeg != 1:
                        new_i = (i + self.cx[jq]) % self.nx
                        new_j = (j + self.cy[jq]) % self.ny
                        if new_i < 0:
                            new_i = 0
                        if new_i > self.nx - 1:
                            new_i = self.nx - 1                        
                        if new_j<0: 
                            new_j=0
                        if new_j>self.ny-1: 
                            new_j=self.ny-1
                        new_node_index = new_j * self.nx * self.num_max_variables + new_i * self.num_max_variables

                        ux =  3.0 * phi_field[new_node_index + jq]   * self.cy[jq]/self.dt
                        uy = -3.0 * phi_field[new_node_index + jq]   * self.cx[jq]/self.dt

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
                    collision_matrix[node_index + iq, node_index + vor_index] = self.dt *self.wi[iq]/6. 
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


    


def gaussian_pair( X, Y, gamma, A, a0, centers, L):
    vor = np.zeros_like(X,dtype=float); u = vor.copy(); v = vor.copy()
    for xc,yc in centers:
        xx = (X-xc+L/2)%L-L/2; yy = (Y-yc+L/2)%L-L/2
        r2 = xx**2+yy**2
        vor += A*gamma/(np.pi*a0)*np.exp(-A*r2/a0)
        factor = np.full_like(r2,A/a0)
        np.divide(-np.expm1(-A*r2/a0),r2,out=factor,where=r2>0)
        factor *= gamma/(2*np.pi)
        u -= factor*yy; v += factor*xx
    return vor,u,v


import csv
import json
import math
from pathlib import Path

import numpy as np


FIELDS = (
    'step', 'time', 'time_star', 'time_gamma_b0_squared',
    'peak_count', 'peak_status', 'peak1_x', 'peak1_y', 'peak2_x', 'peak2_y',
    'b', 'b_over_b0', 'circulation_net', 'circulation_restored',
    'E_Gamma', 'omega_max_abs', 'omega_max_normalized', 'enstrophy',
    'enstrophy_normalized', 't_m_star',
)


def periodic_delta(a, b, length):
    return (a - b + length / 2) % length - length / 2


def _refine_peak(w, j, i, dx, dy):
    ny, nx = w.shape
    p = lambda dj, di: w[(j + dj) % ny, (i + di) % nx]
    c = p(0, 0)
    g = np.array([(p(0, 1)-p(0, -1))/2, (p(1, 0)-p(-1, 0))/2])
    cross = (p(1, 1)-p(1, -1)-p(-1, 1)+p(-1, -1))/4
    H = np.array([[p(0, 1)+p(0, -1)-2*c, cross],
                  [cross, p(1, 0)+p(-1, 0)-2*c]])
    offset = np.zeros(2)
    if np.all(np.linalg.eigvalsh(H) < 0):
        try:
            d = np.linalg.solve(H, -g)
            if np.all(np.abs(d) <= .75):
                offset = d
        except np.linalg.LinAlgError:
            pass
    return ((i+offset[0])*dx % (nx*dx), (j+offset[1])*dy % (ny*dy))


def resolved_peaks(w, dx, dy, relative_height=.20, min_separation_cells=2.0):
    w = np.asarray(w, dtype=float)
    if w.ndim != 2 or min(w.shape) < 3 or not np.isfinite(w).all():
        raise ValueError('Peak detection requires a finite 2-D grid >= 3x3.')
    if not (0 < relative_height < 1 and min_separation_cells > 0 and dx > 0 and dy > 0):
        raise ValueError('Invalid peak detection parameters.')
    ny, nx = w.shape
    mean, maximum = float(w.mean()), float(w.max())
    span = maximum - mean
    tol = 64 * np.finfo(float).eps * max(float(np.max(np.abs(w))), 1e-300)
    if span <= tol:
        return []
    candidate = w >= mean + relative_height*span
    lower_neighbor = np.zeros_like(candidate)
    offsets = [(j, i) for j in (-1, 0, 1) for i in (-1, 0, 1) if (j, i) != (0, 0)]
    for dj, di in offsets:
        neighbor = np.roll(w, (dj, di), axis=(0, 1))
        candidate &= w >= neighbor - tol
        lower_neighbor |= w > neighbor + tol
    remaining = set(map(tuple, np.argwhere(candidate)))
    peaks = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        component = [seed]
        for j, i in component:
            for dj, di in offsets:
                p = ((j+dj) % ny, (i+di) % nx)
                if p in remaining and abs(w[p]-w[j, i]) <= tol:
                    remaining.remove(p)
                    component.append(p)
        if not any(lower_neighbor[p] for p in component):
            continue
        j, i = max(component, key=lambda p: w[p])
        if len(component) == 1:
            x, y = _refine_peak(w, j, i, dx, dy)
        else:
            a = np.asarray(component)
            x = (i*dx + np.mean(periodic_delta(a[:, 1]*dx, i*dx, nx*dx))) % (nx*dx)
            y = (j*dy + np.mean(periodic_delta(a[:, 0]*dy, j*dy, ny*dy))) % (ny*dy)
        peaks.append((float(x), float(y), float(w[j, i])))
    peaks.sort(key=lambda p: (-p[2], p[0], p[1]))
    selected = []
    for p in peaks:
        if all(math.hypot(periodic_delta(p[0], q[0], nx*dx)/dx,
                          periodic_delta(p[1], q[1], ny*dy)/dy) >= min_separation_cells
               for q in selected):
            selected.append(p)
    return selected


class VortexMetrics:
    def __init__(self, directory, initial_vorticity, *, dx, dy, dt, b0, gamma,
                 background, sample_interval=2, plot_interval=100,
                 relative_height=.20, min_separation_cells=2., confirm_samples=5,
                 resume_step=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.directory / 'vortex_metrics.csv'
        self.config_path = self.directory / 'metrics_config.json'
        self.summary_path = self.directory / 'merging_summary.json'
        w = np.asarray(initial_vorticity, dtype=float)
        if w.ndim != 2 or min(w.shape) < 3 or not np.isfinite(w).all():
            raise ValueError('Invalid initial vorticity.')
        if not all(np.isfinite(v) and v > 0 for v in (dx,dy,dt,b0,gamma)) or not np.isfinite(background):
            raise ValueError('Invalid diagnostic scales.')
        if not (isinstance(sample_interval, int) and sample_interval >= 1 and
                isinstance(plot_interval, int) and plot_interval >= 1 and
                isinstance(confirm_samples, int) and confirm_samples >= 2 and
                0 < relative_height < 1 and min_separation_cells > 0):
            raise ValueError('Invalid diagnostic configuration.')
        self.shape = w.shape
        self.dx,self.dy,self.dt,self.b0,self.gamma = map(float,(dx,dy,dt,b0,gamma))
        self.background = float(background)
        self.T0 = 2*np.pi**2*self.b0**2/self.gamma
        self.sample_interval,self.plot_interval = sample_interval,plot_interval
        self.relative_height,self.min_separation_cells = relative_height,min_separation_cells
        self.confirm_samples = confirm_samples
        self.area_cell = self.dx*self.dy
        self.net0 = float(w.sum(dtype=float)*self.area_cell)
        self.circulation0 = self.net0 + self.background*w.size*self.area_cell
        self.max0 = float(np.max(np.abs(w)))
        self.Z0 = float(.5*np.sum(w*w)*self.area_cell)
        if self.max0 <= 0 or self.Z0 <= 0 or abs(self.circulation0) <= 1e-14*abs(2*self.gamma):
            raise ValueError('Cannot normalize: initial peak, enstrophy or restored circulation is zero.')
        self.config = dict(schema_version=1, nx=w.shape[1], ny=w.shape[0], dx=self.dx,dy=self.dy,dt=self.dt,
                           b0=self.b0,gamma_single=self.gamma,background=self.background,
                           time_scale_T0=self.T0, sample_interval=sample_interval,plot_interval=plot_interval,
                           peak_relative_height=relative_height,peak_min_separation_cells=min_separation_cells,
                           merge_confirm_samples=confirm_samples, net_circulation_initial=self.net0,
                           restored_circulation_initial=self.circulation0, omega_max_abs_initial=self.max0,
                           enstrophy_initial=self.Z0,
                           time_star_definition='t/T0, T0=2*pi^2*b0^2/gamma_single',
                           E_Gamma_definition='abs(net(t)-net(0))/abs(restored(0)); fraction, not percent',
                           peak_definition='8-neighbor local maxima, relative height above field mean, periodic distance suppression, quadratic subgrid fit',
                           merger_definition='after observing two peaks, first of consecutive single-resolved-peak samples; completion proxy, not onset',
                           enstrophy_definition='0.5 * integral simulated omega^2 dA',
                           distance_definition='minimum-image peak distance; b=0 for one resolved peak; NaN for zero or >2 peaks')
        self.rows = []
        self.event = None
        self.pending_start = None
        self.pending_count = 0
        self.history_complete = True
        self.reappearance = False
        self.had_two_peaks = False
        if resume_step is not None:
            if not isinstance(resume_step, int) or resume_step < 0:
                raise ValueError('resume_step must be a nonnegative int.')
            if self.csv_path.exists():
                if not self.config_path.exists():
                    raise ValueError('Missing metrics_config.json for existing CSV; refusing ambiguous restart.')
                old = json.loads(self.config_path.read_text(encoding='utf-8'))
                for k, v in self.config.items():
                    if k == 'plot_interval':
                        continue
                    ov = old.get(k)
                    if isinstance(v, (float,int)):
                        equal = isinstance(ov, (float,int)) and np.isclose(v,ov,rtol=1e-12,atol=1e-15)
                    else:
                        equal = v == ov
                    if not equal:
                        raise ValueError(f'Metrics restart mismatch in {k}: {ov!r} != {v!r}')
                with self.csv_path.open(newline='',encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    if tuple(reader.fieldnames or ()) != FIELDS:
                        raise ValueError('Unexpected metrics CSV columns.')
                    last = -1
                    for raw in reader:
                        r = {k: (raw[k] if k == 'peak_status' else int(raw[k]) if k in ('step','peak_count') else float(raw[k] or 'nan')) for k in FIELDS}
                        if r['step'] <= last:
                            raise ValueError('Metrics CSV steps must be strictly increasing.')
                        last = r['step']
                        if r['step'] <= resume_step:
                            self._register(r)
                if not self.rows or self.rows[0]['step'] != 0:
                    raise ValueError('Existing metrics CSV is missing the initial sample.')
            elif resume_step > 0:
                self.history_complete = False
                self._register(self._measure(0,w))
        self._write_json(self.config_path,self.config)
        self._rewrite_csv()
        self._write_summary()

    @staticmethod
    def _write_json(path, data):
        tmp = path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        tmp.replace(path)

    @staticmethod
    def _csv_row(row):
        return {k: ('' if isinstance(v,float) and not math.isfinite(v) else v) for k,v in row.items()}

    def _rewrite_csv(self):
        tmp = self.csv_path.with_suffix('.csv.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self._csv_row(r) for r in self.rows)
        tmp.replace(self.csv_path)

    def _measure(self, step, w):
        w = np.asarray(w,dtype=float)
        if w.shape != self.shape or not np.isfinite(w).all():
            raise ValueError('Vorticity field shape mismatch or non-finite values.')
        peaks = resolved_peaks(w,self.dx,self.dy,self.relative_height,self.min_separation_cells)
        n = len(peaks)
        nan = float('nan')
        p1 = peaks[0][:2] if n else (nan,nan)
        p2 = peaks[1][:2] if n == 2 else (nan,nan)
        if n == 2:
            b = math.hypot(periodic_delta(p1[0],p2[0],self.shape[1]*self.dx),
                           periodic_delta(p1[1],p2[1],self.shape[0]*self.dy))
            status = 'two_peaks'
        elif n == 1:
            b,status = 0.,'single_resolved_peak'
        else:
            b,status = nan,'no_resolved_peak' if n==0 else 'ambiguous_multiple_peaks'
        net = float(w.sum(dtype=float)*self.area_cell)
        max_abs = float(np.max(np.abs(w)))
        Z = float(.5*np.sum(w*w)*self.area_cell)
        t = step*self.dt
        return dict(step=step,time=t,time_star=t/self.T0,time_gamma_b0_squared=t*self.gamma/self.b0**2,
                    peak_count=n,peak_status=status,peak1_x=p1[0],peak1_y=p1[1],peak2_x=p2[0],peak2_y=p2[1],
                    b=b,b_over_b0=b/self.b0,circulation_net=net,
                    circulation_restored=net+self.background*w.size*self.area_cell,
                    E_Gamma=abs(net-self.net0)/abs(self.circulation0),omega_max_abs=max_abs,
                    omega_max_normalized=max_abs/self.max0,enstrophy=Z,enstrophy_normalized=Z/self.Z0,
                    t_m_star=nan)

    def _register(self, row):
        prev = self.rows[-1]['step'] if self.rows else None
        gap = (prev is None and row['step'] != 0) or (prev is not None and row['step']-prev > self.sample_interval)
        if gap:
            self.history_complete = False
            self.pending_start,self.pending_count = None,0
        if row['peak_count'] == 2:
            self.had_two_peaks = True
        if row['peak_count'] == 1:
            if self.pending_count == 0:
                self.pending_start = row['step']
            self.pending_count += 1
            if self.event is None and self.had_two_peaks and self.pending_count >= self.confirm_samples:
                first = self.pending_start
                self.event = dict(merger_step=first, merger_time=first*self.dt,
                                  t_m_star=first*self.dt/self.T0,
                                  t_m_gamma_b0_squared=first*self.dt*self.gamma/self.b0**2,
                                  confirmed_at_step=row['step'],history_complete_at_confirmation=self.history_complete)
        else:
            if self.event is not None and row['peak_count'] >= 2:
                self.reappearance = True
            self.pending_start,self.pending_count = None,0
        row['t_m_star'] = self.event['t_m_star'] if self.event else float('nan')
        self.rows.append(row)

    def _write_summary(self):
        data = dict(status=('detected' if self.event else 'not_detected_in_observed_history'),
                    history_complete=self.history_complete, last_sample_step=self.rows[-1]['step'] if self.rows else None,
                    sample_count=len(self.rows), consecutive_single_peak_samples=self.pending_count,
                    two_peaks_observed=self.had_two_peaks,
                    multiple_peaks_reappeared_after_confirmation=self.reappearance,
                    merger_step=None,merger_time=None,t_m_star=None,t_m_gamma_b0_squared=None,
                    confirmed_at_step=None,history_complete_at_confirmation=None,
                    definition=self.config['merger_definition'],time_scale_T0=self.T0)
        if self.event:
            data.update(self.event)
        self._write_json(self.summary_path,data)
        return data

    def record(self, step, vorticity):
        if not isinstance(step,(int,np.integer)) or step<0:
            raise ValueError('step must be a nonnegative integer.')
        step=int(step)
        if self.rows and step <= self.rows[-1]['step']:
            if step == self.rows[-1]['step']:
                probe = self._measure(step,vorticity)
                for k in ('circulation_net','omega_max_abs','enstrophy','b_over_b0'):
                    if not np.isclose(probe[k],self.rows[-1][k],rtol=1e-10,atol=1e-12,equal_nan=True):
                        raise ValueError(f'Restart checkpoint disagrees with metrics CSV: {k}')
                return self.rows[-1]
            raise ValueError('Metrics steps must be increasing.')
        row = self._measure(step,vorticity)
        self._register(row)
        with self.csv_path.open('a',newline='',encoding='utf-8') as f:
            csv.DictWriter(f,fieldnames=FIELDS).writerow(self._csv_row(row))
        self._write_summary()
        return row

    def save_plots(self):
        if not self.rows:
            return
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        plot_rows=[]
        for r in self.rows:
            if plot_rows and r['step']-plot_rows[-1]['step']>self.sample_interval:
                plot_rows.append(dict.fromkeys(FIELDS,float('nan')))
            plot_rows.append(r)
        t=np.array([r['time_star'] for r in plot_rows])
        with mpl.rc_context({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                             'font.size':11,'mathtext.fontset':'stix','axes.grid':True,
                             'grid.alpha':.22,'axes.spines.top':False,'axes.spines.right':False}):
            fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
            specs=[('b_over_b0',r'Vortex-center separation $b/b_0$','(a)'),
                   ('E_Gamma',r'Circulation conservation error $E_\Gamma$','(b)'),
                   ('omega_max_normalized',r'Normalized maximum vorticity $\omega_{\max}/\omega_{\max,0}$','(c)'),
                   ('enstrophy_normalized',r'Normalized enstrophy $Z/Z_0$','(d)')]
            for ax,(key,label,panel) in zip(axes.flat,specs):
                y=np.array([r[key] for r in plot_rows])
                ax.plot(t,y,color='#225b82',lw=1.7,marker='o' if len(t)<=2 else None,ms=3)
                ax.set_title(panel+' '+label,loc='left',fontsize=11)
                ax.set_xlabel(r'$t^*=t/T_0$')
                if key == 'E_Gamma':
                    ax.set_yscale('symlog',linthresh=1e-15)
                    ax.set_ylim(bottom=0)
                elif key=='b_over_b0':
                    ax.set_ylim(bottom=0)
                if self.event is not None:
                    ax.axvline(self.event['t_m_star'],color='#ad4b37',ls='--',lw=1.1,label=r'$t_m^*$')
                    if key=='b_over_b0':
                        ax.legend(frameon=False,loc='best')
            status=(r'$t_m^*=$'+f"{self.event['t_m_star']:.6g}" if self.event else 'Merger not yet detected')
            if not self.history_complete:
                status += ' (incomplete sample history)'
            fig.suptitle('Vortex-pair merging diagnostics | '+status,fontsize=13)
            for ext in ('png','pdf'):
                fig.savefig(self.directory/f'vortex_metrics.{ext}',dpi=300,bbox_inches='tight')
            plt.close(fig)

    def finalize(self):
        self._write_summary()
        self.save_plots()
        return self._write_summary()


import numpy as np

class ClassicalVPM:
    def __init__(self, nx, ny, dx):
        self.nx, self.ny, self.dx = int(nx), int(ny), float(dx)
        self.cx = np.array([0,1,0,-1,0,1,-1,-1,1])
        self.cy = np.array([0,0,1,0,-1,1,1,-1,-1])
        self.w = np.array([4/9]+[1/9]*4+[1/36]*4)
        kx=2*np.pi*np.fft.fftfreq(nx); ky=2*np.pi*np.fft.fftfreq(ny)
        self.W = (2+np.cos(ky[:,None]))*(2+np.cos(kx[None,:]))/9
        self.last_poisson = {}

    @staticmethod
    def macro(f):
        return np.sum(f,axis=-1)

    def equilibrium(self, w, u=None, v=None):
        cu = 0 if u is None else 3*(u[...,None]*self.cx+v[...,None]*self.cy)
        return w[...,None]*self.w*(1+cu)

    def stream(self, f):
        out=np.empty_like(f)
        for i in range(9):
            out[...,i]=np.roll(f[...,i],(int(self.cy[i]),int(self.cx[i])),axis=(0,1))
        return out

    def weighted_shift(self, w):
        return self.macro(self.stream(self.equilibrium(w)))

    def velocity(self, phi):
        e,west=np.roll(phi,-1,1),np.roll(phi,1,1)
        n,s=np.roll(phi,-1,0),np.roll(phi,1,0)
        ne,nw=np.roll(n,-1,1),np.roll(n,1,1)
        se,sw=np.roll(s,-1,1),np.roll(s,1,1)
        return (4*(n-s)+ne+nw-se-sw)/(12*self.dx), -(4*(e-west)+ne+se-nw-sw)/(12*self.dx)

    def poisson_fft(self, vor):
        source=vor-vor.mean(); den=1-self.W
        rhs=self.dx**2/6*self.W*np.fft.fft2(source)
        hat=np.zeros_like(rhs)
        np.divide(rhs,den,out=hat,where=np.abs(den)>1e-14)
        hat[0,0]=0
        return np.fft.ifft2(hat).real

    def solve_phi(self, g, vor, omega=1., mode='fft_predictor', tol=1e-8, max_iter=10000):
        if omega != 1 or mode not in ('fft_predictor','iterative'):
            raise ValueError('Reference requires omega_phi=1 and a supported Poisson mode.')
        source=vor-vor.mean(); scale=max(float(np.sqrt(np.mean(source**2))),1e-15)
        if mode=='fft_predictor':
            g=self.equilibrium(self.poisson_fft(source))
        for k in range(1,max_iter+1):
            post=(1-omega)*g+omega*self.equilibrium(self.macro(g))
            post+=self.equilibrium(source)*(1/omega-.5)*self.dx**2/3
            g=self.stream(post)
            g-=self.macro(g).mean()*self.w
            phi=self.macro(g)
            lap=6*(self.weighted_shift(phi)-phi)/self.dx**2
            rms=float(np.sqrt(np.mean((lap+self.weighted_shift(source))**2)))
            self.last_poisson=dict(iterations=k,rms=rms,relative=rms/scale)
            if rms<=tol*scale+1e-13:
                return g
            if mode=='fft_predictor':
                raise RuntimeError(f'Classical FFT predictor residual too large: {rms:.3e}')
        raise RuntimeError(f'Classical Poisson failed after {max_iter} iterations: {rms:.3e}')

    def initialize(self, vor, omegap=1., **kwargs):
        vor=np.asarray(vor,dtype=float)
        if vor.shape!=(self.ny,self.nx): raise ValueError('Initial field shape mismatch.')
        phi=self.poisson_fft(vor); u,v=self.velocity(phi)
        f=self.equilibrium(vor,u,v)
        g=self.solve_phi(self.equilibrium(phi),vor,omegap,**kwargs)
        return f,g

    def advance(self, f, g, omegav, omegap=1., **kwargs):
        u,v=self.velocity(self.macro(g))
        f=self.stream((1-omegav)*f+omegav*self.equilibrium(self.macro(f),u,v))
        if not np.isfinite(f).all(): raise FloatingPointError('Non-finite classical vorticity PDFs.')
        g=self.solve_phi(g,self.macro(f),omegap,**kwargs)
        return f,g


import csv, json, math
from pathlib import Path
import numpy as np

KEYS=('b_over_b0','E_Gamma','omega_max_normalized','enstrophy_normalized','peak_count','t_m_star')
ERRORS=('vorticity_rmse','streamfunction_rmse','velocity_rmse','vorticity_relative_l2','streamfunction_relative_l2','velocity_relative_l2')

class VPMComparison:
    def __init__(self,directory,quantum_metrics,classical_metrics,backend,poisson_mode,resume_step=None):
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        self.q=quantum_metrics; self.c=classical_metrics
        self.backend=backend; self.poisson_mode=poisson_mode
        self.q_label='Original QLBM (Qiskit)'
        self.errors={}; self.csv_path=self.directory/'comparison_metrics.csv'
        self.metadata=dict(backend=backend,poisson_mode=poisson_mode,reference='Independent classical D2Q9 BGK with FFT-predicted converged Poisson; original QLBM uses one lagged streamfunction step and its original collision formula',metric_config=quantum_metrics.config,field_error_definition='RMSE=sqrt(mean(diff^2)); velocity uses both components; relative L2 uses classical field norm; psi gauge removed')
        cfg=self.directory/'comparison_config.json'
        if resume_step is not None and self.csv_path.exists():
            if not cfg.exists() or json.loads(cfg.read_text())!=self.metadata:
                raise ValueError('Comparison restart configuration mismatch; use a new output directory.')
            with self.csv_path.open(newline='',encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    k=int(r['step'])
                    if k<=resume_step and r.get('vorticity_rmse'):
                        self.errors[k]={name:float(r[name]) if r[name] else math.nan for name in ERRORS}
        cfg.write_text(json.dumps(self.metadata,indent=2),encoding='utf-8')

    @staticmethod
    def _error(a,b):
        d=np.asarray(a)-np.asarray(b)
        norm=float(np.linalg.norm(b)); err=float(np.linalg.norm(d))
        return err,err/norm if norm>0 else (0. if err==0 else math.nan)

    def record(self,step,qw,qp,qu,qv,cw,cp,cu,cv):
        qp=qp-qp.mean(); cp=cp-cp.mean()
        pairs=((qw,cw),(qp,cp),(np.stack((qu,qv)),np.stack((cu,cv))))
        vals={}
        for name,(a,b) in zip(('vorticity','streamfunction','velocity'),pairs):
            if np.shape(a)!=np.shape(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('Invalid comparison field.')
            err,rel=self._error(a,b)
            vals[name+'_rmse']=err/np.sqrt(qw.size)
            vals[name+'_relative_l2']=rel
        self.errors[int(step)]=vals
        return vals

    def _aligned(self):
        c={r['step']:r for r in self.c.rows}
        return [(r,c[r['step']]) for r in self.q.rows if r['step'] in c]

    def save(self,plots=True):
        pairs=self._aligned()
        fields=['step','time','time_star']+[p+k for k in KEYS for p in ('quantum_','classical_','abs_diff_')]+list(ERRORS)
        tmp=self.csv_path.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for q,c in pairs:
                row={k:q[k] for k in ('step','time','time_star')}
                for k in KEYS:
                    row.update({'quantum_'+k:q[k],'classical_'+k:c[k],'abs_diff_'+k:abs(q[k]-c[k])})
                row.update(self.errors.get(q['step'],{}))
                writer.writerow({k:('' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in row.items()})
        tmp.replace(self.csv_path)
        qe,ce=self.q.event,self.c.event
        summary={'quantum':self.q._write_summary(),'classical':self.c._write_summary(),
                 'absolute_merging_time_star_difference':abs(qe['t_m_star']-ce['t_m_star']) if qe and ce else None,
                 'aligned_samples':len(pairs),'field_error_samples':len(self.errors)}
        (self.directory/'comparison_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        if plots and pairs: self.plot(pairs)
        return summary

    def plot(self,pairs):
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        specs=[('b_over_b0',r'(a) Vortex-center separation $b/b_0$'),('E_Gamma',r'(b) Circulation conservation error $E_\Gamma$'),('omega_max_normalized',r'(c) Normalized maximum vorticity $\omega_{\max}/\omega_{\max,0}$'),('enstrophy_normalized',r'(d) Normalized enstrophy $Z/Z_0$')]
        qrows=[]; crows=[]
        for q,c in pairs:
            if qrows and q['step']-qrows[-1]['step']>self.q.sample_interval:
                gap=dict(step=q['step'],time_star=np.nan,**{k:np.nan for k in KEYS}); qrows.append(gap); crows.append(gap)
            qrows.append(q); crows.append(c)
        t=[r['time_star'] for r in qrows]
        with mpl.rc_context({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11,'mathtext.fontset':'stix','axes.grid':True,'grid.alpha':.22}):
            fig,axes=plt.subplots(2,2,figsize=(11,7.5),constrained_layout=True)
            for ax,(k,title) in zip(axes.flat,specs):
                ax.plot(t,[r[k] for r in qrows],color='#225b82',lw=2,label=self.q_label)
                ax.plot(t,[r[k] for r in crows],color='#bb552d',ls='--',lw=1.6,label='Classical D2Q9 LBM',marker='o' if len(t)<=2 else None,ms=3)
                ax.set_title(title,loc='left',fontsize=11); ax.set_xlabel(r'$t^*=t/T_0$')
                if k=='E_Gamma': ax.set_yscale('symlog',linthresh=1e-15); ax.set_ylim(bottom=0)
                if k=='b_over_b0': ax.set_ylim(bottom=0)
                for m,color,ls in ((self.q,'#225b82',':'),(self.c,'#bb552d','-.')):
                    if m.event: ax.axvline(m.event['t_m_star'],color=color,ls=ls,lw=1.2)
                ax.legend(frameon=False,fontsize=9)
            label=lambda m: f"{m.event['t_m_star']:.6g}" if m.event else 'not detected'
            fig.suptitle(f'Vortex-pair comparison | merger t*: quantum={label(self.q)}, classical={label(self.c)}',fontsize=13)
            for ext in ('png','pdf'): fig.savefig(self.directory/f'vortex_metrics_comparison.{ext}',dpi=300,bbox_inches='tight')
            plt.close(fig)
            fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
            for name,label in zip(ERRORS[:3],('Vorticity','Streamfunction','Velocity')):
                ax.plot(t,[self.errors.get(r['step'],{}).get(name,np.nan) if np.isfinite(r['time_star']) else np.nan for r in qrows],label=label)
            ax.set_yscale('symlog',linthresh=1e-16); ax.set_ylim(bottom=0); ax.set_xlabel(r'$t^*=t/T_0$'); ax.set_ylabel('Absolute RMSE'); ax.legend(frameon=False); ax.set_title('Original QLBM vs classical D2Q9: field errors')
            for ext in ('png','pdf'): fig.savefig(self.directory/f'field_rmse.{ext}',dpi=300,bbox_inches='tight')
            plt.close(fig)


def export_paper_summary(directory, expected_final_step=None):
    directory = Path(directory)
    config = json.loads((directory/'comparison_config.json').read_text(encoding='utf-8'))
    summary = json.loads((directory/'comparison_summary.json').read_text(encoding='utf-8'))
    with (directory/'comparison_metrics.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('No aligned QLBM/classical samples to summarize.')
    steps = [int(r['step']) for r in rows]
    if any(b <= a for a,b in zip(steps,steps[1:])):
        raise ValueError('Comparison steps must be strictly increasing.')
    if len(rows) != summary['aligned_samples']:
        raise ValueError('Comparison CSV and summary are inconsistent; save comparison again.')
    interval = int(config['metric_config']['sample_interval'])
    confirm_samples = int(config['metric_config']['merge_confirm_samples'])
    final_step = steps[-1]
    final_time_star = float(rows[-1]['time_star'])
    full_history = (steps[0] == 0 and all(b-a <= interval for a,b in zip(steps,steps[1:])))
    full_history = full_history and all(summary[k]['history_complete'] and
        summary[k]['last_sample_step'] == final_step and summary[k]['sample_count'] == len(rows)
        for k in ('quantum','classical'))
    if expected_final_step is not None:
        full_history = full_history and final_step == int(expected_final_step)
    def number(value):
        if value is None or value == '': return None
        value = float(value)
        return value if math.isfinite(value) else None
    results = []
    for key, label in (('quantum', 'QLBM ('+config['backend']+')'), ('classical','Classical D2Q9 LBM')):
        event = summary[key]
        e = [number(r[key+'_E_Gamma']) for r in rows]
        if any(x is None or x < 0 for x in e):
            raise ValueError('Missing, non-finite or negative circulation error: '+key)
        imax = max(range(len(e)), key=e.__getitem__)
        results.append(dict(method=label, merger_status=event['status'],
            merging_step=event['merger_step'], merging_t_star=number(event['t_m_star']),
            merger_confirmed_at_step=event['confirmed_at_step'],
            merger_history_complete=event['history_complete_at_confirmation'],
            multiple_peaks_reappeared=event['multiple_peaks_reappeared_after_confirmation'],
            max_E_Gamma=e[imax], max_E_Gamma_step=steps[imax],
            final_b_over_b0=number(rows[-1][key+'_b_over_b0']),
            final_peak_count=int(float(rows[-1][key+'_peak_count'])),
            final_normalized_max_vorticity=number(rows[-1][key+'_omega_max_normalized']),
            final_normalized_enstrophy=number(rows[-1][key+'_enstrophy_normalized']),
            final_step=final_step, final_time_star=final_time_star,
            first_sample_step=steps[0], sample_interval=interval,
            sample_count=len(rows), complete_aligned_history=full_history))
    q,c = results
    fmt = lambda v: 'not detected / undefined' if v is None else f'{v:.8e}'
    lines = ['='*72, 'Comment 10 — paper data summary (Fig. 7)', '='*72,
             f"Backend: {config['backend']}; Poisson mode: {config['poisson_mode']}",
             f'Steps: {steps[0]}–{final_step}; final t* = {final_time_star:.8f}',
             f'Metrics: every {interval} physical steps (+ final endpoint); {len(rows)} aligned samples',
             f'Merging confirmation: {confirm_samples} consecutive single-peak samples after a two-peak stage',
             'Maximum E_Gamma is over the recorded aligned samples, not unsampled steps.',
             '', 'Required values for the manuscript:']
    for r in results:
        lines += [f"{r['method']}: t_m* = {fmt(r['merging_t_star'])}; "
                  f"merging step = {r['merging_step']}; max E_Gamma = {r['max_E_Gamma']:.8e} "
                  f"(step {r['max_E_Gamma_step']})"]
        if r['merging_t_star'] is None:
            lines.append('  No confirmed merger in the observed history; do not fill in a merger time.')
        if r['multiple_peaks_reappeared']:
            lines.append('  WARNING: multiple resolved peaks reappeared; verify physical merger using contours.')
        if r['merging_t_star'] is not None and not r['merger_history_complete']:
            lines.append('  WARNING: incomplete history at merger confirmation; event may not be the first.')
    if not full_history:
        lines.append('WARNING: incomplete/misaligned history or final step mismatch. Report only the observed interval.')
    qe,ce=q['max_E_Gamma'],c['max_E_Gamma']
    if qe>0 and ce>0 and math.floor(math.log10(qe))==math.floor(math.log10(ce)):
        exponent=math.floor(math.log10(qe))
        lines.append(f'Shared maximum circulation error scale (scientific-notation decade): 10^{exponent}')
    else:
        lines.append('Maximum circulation errors do not share a nonzero decade; report the two values separately (or both zero if applicable).')
    lines += ['', 'Optional final values (already computed; no extra simulation):']
    for r in results:
        lines.append(f"{r['method']}: b/b0 = {fmt(r['final_b_over_b0'])}; "
                     f"omega_max/omega_max0 = {fmt(r['final_normalized_max_vorticity'])}; "
                     f"Z/Z0 = {fmt(r['final_normalized_enstrophy'])}; resolved peaks = {r['final_peak_count']}")
    lines += ['A single resolved peak is stored as b/b0=0 by the original diagnostic convention; it is not a measured two-core distance.',
              'Use the detected merging time as a resolution-dependent proxy and verify against vorticity contours.',
              'No runtime or additional field RMSE calculation is used in this summary.', '='*72]
    report='\n'.join(lines)+'\n'
    (directory/'paper_summary.txt').write_text(report,encoding='utf-8')
    with (directory/'paper_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    print(report)
    print('Paper summary files:', directory/'paper_summary.txt', directory/'paper_summary.csv', sep='\n')
    return results
