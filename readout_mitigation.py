"""
Readout mitigation per i circuiti di Ising.ipynb e VQE.ipynb.

Idea: la misura distorce le probabilita'   p_misurata = A @ p_vera,
con A[i, j] = P(leggo i | lo stato era j).
Un osservabile diagonale o (un valore per bitstringa) si corregge con

    <o> = o . (A^-1 p) = w . p       dove  A^T w = o

cioe' e' una normale media sugli shot, con pesi corretti w al posto di o.
Quindi anche l'errore statistico si calcola in modo esatto.

Convenzione Qiskit: nelle bitstringhe il bit classico 0 e' quello piu' a DESTRA.
"""
from functools import reduce

import numpy as np


# ---------------------------------------------------------------------------
# 1. Quali qubit fisici sono stati misurati
# ---------------------------------------------------------------------------
def measured_qubits(circuit):
    """Tupla dei qubit FISICI di un circuito transpilato, ordinata per bit classico."""
    mapping = {}
    for inst in circuit.data:
        if inst.operation.name == "measure":
            clbit = circuit.find_bit(inst.clbits[0]).index
            mapping[clbit] = circuit.find_bit(inst.qubits[0]).index
    return tuple(mapping[c] for c in sorted(mapping))


# ---------------------------------------------------------------------------
# 2. Esecuzione: stessa interfaccia per Aer e per l'hardware
# ---------------------------------------------------------------------------
def runner_aer(simulator, seed=123):
    def run(circuits, shots):
        counts = simulator.run(circuits, shots=shots,
                               seed_simulator=seed).result().get_counts()
        return counts if isinstance(counts, list) else [counts]
    return run


def runner_ibm(sampler):
    def run(circuits, shots):
        job = sampler.run(circuits, shots=shots)
        print("Job di calibrazione:", job.job_id())   # salvalo!
        return [r.data.meas.get_counts() for r in job.result()]
    return run


# ---------------------------------------------------------------------------
# 3a. Matrici di assegnazione da circuiti di calibrazione
# ---------------------------------------------------------------------------
def _counts_to_probs(counts, n):
    p = np.zeros(2**n)
    for bitstring, c in counts.items():
        p[int(bitstring, 2)] += c
    return p / p.sum()


def _local_matrix(p10, p01):
    """Matrice di un qubit. p10 = P(leggo 1 | 0),  p01 = P(leggo 0 | 1)."""
    return np.array([[1 - p10, p01],
                     [p10, 1 - p01]])


def _tensor(matrices):
    """matrices[k] si riferisce al bit k; il bit 0 va per ultimo nel kron."""
    return reduce(np.kron, matrices[::-1])


def calibration_matrices(circuits, runner, shots=10_000, method="local"):
    """
    Restituisce una matrice A per ogni circuito (transpilato e con measure_all).

    method="local": 2 circuiti (000, 111); errori di lettura indipendenti.
    method="full" : 2^n circuiti (8 per n=3); include anche il crosstalk.
    La calibrazione si fa una volta sola per ogni diverso set di qubit fisici.
    """
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    if method not in ("local", "full"):
        raise ValueError("method deve essere 'local' o 'full'")

    layouts = [measured_qubits(qc) for qc in circuits]
    n_wires = circuits[0].num_qubits
    cal_circuits, jobs = [], []

    for layout in dict.fromkeys(layouts):           # layout senza ripetizioni
        n = len(layout)
        states = range(2**n) if method == "full" else (0, 2**n - 1)
        for state in states:
            q_reg = QuantumRegister(n_wires, "q")
            meas = ClassicalRegister(n, "meas")      # stesso nome di measure_all()
            qc = QuantumCircuit(q_reg, meas)
            for k, q in enumerate(layout):
                if (state >> k) & 1:
                    qc.x(q)                          # prepara |1> sul qubit k
            qc.measure(list(layout), list(range(n)))
            cal_circuits.append(qc)
        jobs.append((layout, list(states)))

    results = iter(runner(cal_circuits, shots))

    matrices = {}
    for layout, states in jobs:
        n = len(layout)
        probs = [_counts_to_probs(next(results), n) for _ in states]
        if method == "full":
            A = np.column_stack(probs)               # colonna j = stato preparato j
        else:
            p_if0, p_if1 = probs
            idx = np.arange(2**n)
            local = []
            for k in range(n):
                is_one = ((idx >> k) & 1) == 1
                local.append(_local_matrix(p_if0[is_one].sum(),
                                           p_if1[~is_one].sum()))
            A = _tensor(local)
        matrices[layout] = A

    return [matrices[layout] for layout in layouts]


# ---------------------------------------------------------------------------
# 3b. Matrici per job hardware GIA' ESEGUITI
# ---------------------------------------------------------------------------
def matrices_from_job(job):
    """
    Usa la calibrazione del backend al momento in cui il job e' partito e i
    circuiti realmente inviati (niente nuova transpilazione, niente QPU).
    """
    props = job.properties()
    if props is None:
        raise RuntimeError("Calibrazione non disponibile per questo job")

    circuits = [pub[0] if isinstance(pub, (list, tuple)) else pub.circuit
                for pub in job.inputs["pubs"]]

    matrices = []
    for qc in circuits:
        local = []
        for q in measured_qubits(qc):
            p10 = props.qubit_property(q, "prob_meas1_prep0")[0]
            p01 = props.qubit_property(q, "prob_meas0_prep1")[0]
            local.append(_local_matrix(p10, p01))
        matrices.append(_tensor(local))
    return matrices


# ---------------------------------------------------------------------------
# 4. Valore di aspettazione mitigato
# ---------------------------------------------------------------------------
def _signs(n):
    """s[b, k] = +1 / -1 del qubit k nella bitstringa di indice b."""
    idx = np.arange(2**n)[:, None]
    return 1 - 2 * ((idx >> np.arange(n)) & 1)


def mitigated_value(counts, A, obs):
    """Media mitigata di un osservabile diagonale e suo errore statistico."""
    n = int(np.log2(len(obs)))
    N = sum(counts.values())
    p = _counts_to_probs(counts, n)
    w = np.linalg.solve(A.T, obs)                    # pesi corretti
    mean = p @ w
    var = max(p @ w**2 - mean**2, 0.0)
    return mean, np.sqrt(var / (N - 1))


# ---------------------------------------------------------------------------
# 5. Versioni mitigate delle funzioni dei notebook (stessi output)
# ---------------------------------------------------------------------------
def expectation_mit(out, matrices):                  # Ising
    if len(out) != len(matrices):
        raise ValueError("Serve una matrice per ogni circuito")
    s = _signs(3)
    q, err = np.zeros((3, len(out))), np.zeros((3, len(out)))
    for i, (counts, A) in enumerate(zip(out, matrices)):
        for k in range(3):
            q[k, i], err[k, i] = mitigated_value(counts, A, s[:, k])
    return (*q, *err)

def all_z_mit(out, matrices):
    """<Z0 Z1 Z2> con readout mitigation, con errore statistico."""
    if len(out) != len(matrices):
        raise ValueError("Serve una matrice per ogni circuito")

    parita = _signs(3).prod(axis=1)      # s0*s1*s2 per le 8 bitstringhe

    q = np.zeros(len(out))
    err = np.zeros(len(out))
    for i, (counts, A) in enumerate(zip(out, matrices)):
        q[i], err[i] = mitigated_value(counts, A, parita)

    return q, err

def correlation_mit(out, matrices):                  # Ising
    s = _signs(3)
    result = []
    for a, b in ((0, 1), (1, 2), (2, 0)):            # stesso ordine del notebook
        result.append(np.array([mitigated_value(c, A, s[:, a] * s[:, b])[0]
                                for c, A in zip(out, matrices)]))
    return tuple(result)


def calculate_energy_mit(oz, ox, theta, matrices_z, matrices_x, h=1.0, J=-1.0):  # VQE
    s = _signs(3)
    obs_z = -h * s.sum(axis=1)
    obs_x = -J * (s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2])
    energy, error = np.zeros(len(theta)), np.zeros(len(theta))
    for i in range(len(theta)):
        ez, sz = mitigated_value(oz[i], matrices_z[i], obs_z)
        ex, sx = mitigated_value(ox[i], matrices_x[i], obs_x)
        energy[i], error[i] = ez + ex, np.hypot(sz, sx)
    return energy, error


def mitigated_counts(counts, A):
    """
    Conteggi corretti, solo per gli istogrammi (plot_histogram).
    A^-1 p puo' avere componenti negative: si prende la distribuzione di
    probabilita' piu' vicina. Per medie ed errori usare le funzioni sopra.
    """
    n = int(np.log2(len(A)))
    N = sum(counts.values())
    quasi = np.linalg.solve(A, _counts_to_probs(counts, n))
    u = np.sort(quasi)[::-1]
    css = np.cumsum(u) - 1
    rho = np.nonzero(u > css / np.arange(1, len(u) + 1))[0][-1]
    p = np.clip(quasi - css[rho] / (rho + 1), 0, None)
    return {format(b, f"0{n}b"): N * v for b, v in enumerate(p) if v > 0}
