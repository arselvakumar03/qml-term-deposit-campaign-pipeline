"""Stage 3 six-qubit campaign outcome simulation and validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

SEED = 42
IDEAL_SHOTS = 10_000
NOISY_SHOTS = 10_000
MC_TRIALS = 100_000


def probability_at_least_three(probabilities: np.ndarray) -> float:
    distribution = np.array([1.0])
    for probability in probabilities:
        distribution = np.convolve(distribution, [1 - probability, probability])
    return float(distribution[3:].sum())


def make_circuit(probabilities: np.ndarray, measure: bool) -> tuple[QuantumCircuit, np.ndarray]:
    angles = 2 * np.arcsin(np.sqrt(probabilities))
    circuit = QuantumCircuit(6, 6 if measure else 0)
    for qubit, angle in enumerate(angles):
        circuit.ry(float(angle), qubit)
    if measure:
        circuit.measure(range(6), range(6))
    return circuit, angles


def success_from_counts(counts: dict[str, int]) -> float:
    shots = sum(counts.values())
    return float(sum(count for bits, count in counts.items() if bits.count("1") >= 3) / shots)


def assignment_matrix(single_qubit: np.ndarray, qubits: int = 6) -> np.ndarray:
    matrix = single_qubit.copy()
    for _ in range(qubits - 1):
        matrix = np.kron(single_qubit, matrix)
    return matrix


def project_probability_simplex(values: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {x >= 0, sum(x) = 1}."""
    sorted_values = np.sort(values)[::-1]
    cumulative = np.cumsum(sorted_values)
    indices = np.arange(1, len(values) + 1)
    positive = sorted_values - (cumulative - 1.0) / indices > 0
    rho = np.flatnonzero(positive)[-1]
    threshold = (cumulative[rho] - 1.0) / (rho + 1)
    projected = np.maximum(values - threshold, 0.0)
    projected[np.argmax(projected)] += 1.0 - projected.sum()
    return projected


def mitigate_counts(counts: dict[str, int], single_qubit: np.ndarray) -> tuple[np.ndarray, float]:
    shots = sum(counts.values())
    observed = np.zeros(64)
    for bitstring, count in counts.items():
        observed[int(bitstring, 2)] = count / shots
    unconstrained = np.linalg.pinv(assignment_matrix(single_qubit)) @ observed
    mitigated = project_probability_simplex(unconstrained)
    success = sum(probability for index, probability in enumerate(mitigated) if index.bit_count() >= 3)
    return mitigated, float(success)


def hardware_telemetry(circuit: QuantumCircuit) -> dict[str, Any]:
    backend = GenericBackendV2(
        num_qubits=20,
        basis_gates=["rz", "sx", "x", "cx"],
        coupling_map=CouplingMap.from_line(20),
        seed=SEED,
    )
    routing_swaps = 0

    def callback(**kwargs):
        nonlocal routing_swaps
        dag = kwargs.get("dag")
        if dag is not None:
            routing_swaps = max(
                routing_swaps, int(dag.count_ops().get("swap", 0))
            )

    routed = transpile(
        circuit,
        backend=backend,
        seed_transpiler=SEED,
        optimization_level=1,
        callback=callback,
    )
    operations = routed.count_ops()
    return {
        "logical_qubits": circuit.num_qubits,
        "physical_qubits": backend.num_qubits,
        "original_depth": int(circuit.depth()),
        "transpiled_depth": int(routed.depth()),
        "single_qubit_gate_count": sum(
            int(operations.get(gate, 0)) for gate in ("rz", "sx", "x")
        ),
        "two_qubit_gate_count": int(operations.get("cx", 0)),
        "swap_count": routing_swaps,
        "backend_name": backend.name,
        "basis_gates": ["rz", "sx", "x", "cx"],
        "seed": SEED,
    }


def errors(estimate: float, exact: float) -> dict[str, float]:
    absolute = abs(estimate - exact)
    return {
        "absolute_error": float(absolute),
        "relative_error": float(absolute / max(abs(exact), 1e-15)),
    }


def run_stage3(stage2_json: Path, output_json: Path) -> dict[str, Any]:
    stage2 = json.loads(stage2_json.read_text(encoding="utf-8"))
    selected_ids = stage2["selected_ids"]
    probabilities = np.asarray(stage2["selected_probabilities"], dtype=float)
    if len(selected_ids) != 6 or len(probabilities) != 6:
        raise ValueError("Stage 3 requires exactly six Stage 2 customers and probabilities.")

    exact = probability_at_least_three(probabilities)
    state_circuit, angles = make_circuit(probabilities, measure=False)
    statevector = Statevector.from_instruction(state_circuit)
    state_probabilities = np.abs(np.asarray(statevector.data)) ** 2
    statevector_success = float(
        sum(probability for index, probability in enumerate(state_probabilities) if index.bit_count() >= 3)
    )

    measured_circuit, _ = make_circuit(probabilities, measure=True)
    ideal_backend = AerSimulator()
    ideal_transpiled = transpile(
        measured_circuit,
        ideal_backend,
        seed_transpiler=SEED,
        optimization_level=2,
    )
    ideal_counts = ideal_backend.run(
        ideal_transpiled, shots=IDEAL_SHOTS, seed_simulator=SEED
    ).result().get_counts()
    ideal_estimate = success_from_counts(ideal_counts)

    single_assignment = np.array([[0.97, 0.04], [0.03, 0.96]])
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(depolarizing_error(0.005, 1), ["ry"])
    noise_model.add_all_qubit_readout_error(
        ReadoutError([[0.97, 0.03], [0.04, 0.96]])
    )
    noisy_backend = AerSimulator(noise_model=noise_model)
    noisy_transpiled = transpile(
        measured_circuit,
        noisy_backend,
        seed_transpiler=SEED,
        optimization_level=0,
        basis_gates=noise_model.basis_gates,
    )
    noisy_counts = noisy_backend.run(
        noisy_transpiled, shots=NOISY_SHOTS, seed_simulator=SEED
    ).result().get_counts()
    noisy_estimate = success_from_counts(noisy_counts)
    mitigated_distribution, mitigated_estimate = mitigate_counts(
        noisy_counts, single_assignment
    )

    rng = np.random.default_rng(SEED)
    samples = rng.random((MC_TRIALS, 6)) < probabilities
    mc_estimate = float((samples.sum(axis=1) >= 3).mean())
    unmitigated_error = abs(noisy_estimate - exact)
    mitigated_error = abs(mitigated_estimate - exact)

    result = {
        "seed": SEED,
        "selected_ids": selected_ids,
        "qubit_order_q0_to_q5": selected_ids,
        "qiskit_bit_ordering": (
            "Qiskit count strings are displayed c5...c0 (left to right); q0 is the "
            "rightmost character. Hamming weight is ordering-invariant."
        ),
        "probabilities_q0_to_q5": probabilities.tolist(),
        "ry_angles_radians_q0_to_q5": angles.tolist(),
        "exact_poisson_binomial_probability_ge_3": exact,
        "statevector": {
            "probability_ge_3": statevector_success,
            **errors(statevector_success, exact),
        },
        "noiseless_finite_shots": {
            "shots": IDEAL_SHOTS,
            "counts": dict(sorted(ideal_counts.items())),
            "probability_ge_3": ideal_estimate,
            **errors(ideal_estimate, exact),
        },
        "noise_model": {
            "single_qubit_depolarizing_probability": 0.005,
            "readout_p_measured_1_given_0": 0.03,
            "readout_p_measured_0_given_1": 0.04,
        },
        "noisy_finite_shots": {
            "shots": NOISY_SHOTS,
            "counts": dict(sorted(noisy_counts.items())),
            "unmitigated_probability_ge_3": noisy_estimate,
            "unmitigated_errors": errors(noisy_estimate, exact),
            "mitigated_probability_ge_3": mitigated_estimate,
            "mitigated_errors": errors(mitigated_estimate, exact),
            "absolute_error_reduction": float(unmitigated_error - mitigated_error),
            "relative_error_reduction_fraction": float(
                (unmitigated_error - mitigated_error) / max(unmitigated_error, 1e-15)
            ),
            "mitigated_distribution": {
                format(index, "06b"): float(value)
                for index, value in enumerate(mitigated_distribution)
            },
            "mitigated_distribution_minimum": float(
                mitigated_distribution.min()
            ),
            "mitigated_distribution_sum": float(
                mitigated_distribution.sum()
            ),
            "mitigation_constraint": (
                "Euclidean projection onto the non-negative probability simplex"
            ),
        },
        "classical_monte_carlo": {
            "trials": MC_TRIALS,
            "probability_ge_3": mc_estimate,
            **errors(mc_estimate, exact),
        },
        "circuit_metrics": {
            "logical_qubits": 6,
            "logical_depth": int(state_circuit.depth()),
            "logical_size": int(state_circuit.size()),
            "logical_operation_counts": {
                str(name): int(count) for name, count in state_circuit.count_ops().items()
            },
            "transpiled_noisy_depth": int(noisy_transpiled.depth()),
            "transpiled_noisy_size": int(noisy_transpiled.size()),
        },
        "hardware_transpilation": hardware_telemetry(measured_circuit),
    }
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2", type=Path, default=Path("stage2_results.json"))
    parser.add_argument("--output", type=Path, default=Path("stage3_results.json"))
    args = parser.parse_args()
    result = run_stage3(args.stage2, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
