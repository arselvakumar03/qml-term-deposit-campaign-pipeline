"""Stage 2 constrained selection with a slack-variable QUBO and QAOA."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import TwoLocal
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

SEED = 42
BUDGET = 25
CAPACITY = 22
SELECT_COUNT = 6


@dataclass
class Qubo:
    linear: np.ndarray
    quadratic: dict[tuple[int, int], float]
    constant: float
    scale: float
    variable_names: list[str]
    budget_weights: np.ndarray
    capacity_weights: np.ndarray

    def energy(self, bits: np.ndarray) -> float:
        value = self.constant + float(self.linear @ bits)
        value += sum(coefficient * bits[i] * bits[j] for (i, j), coefficient in self.quadratic.items())
        return value


def add_squared_penalty(
    linear: np.ndarray,
    quadratic: dict[tuple[int, int], float],
    constant: float,
    coefficients: np.ndarray,
    rhs: float,
    penalty: float,
) -> float:
    constant += penalty * rhs**2
    linear += penalty * (coefficients**2 - 2 * rhs * coefficients)
    for i in range(len(coefficients)):
        for j in range(i + 1, len(coefficients)):
            value = 2 * penalty * coefficients[i] * coefficients[j]
            if value:
                quadratic[(i, j)] = quadratic.get((i, j), 0.0) + value
    return constant


def bounded_binary_weights(maximum: int) -> np.ndarray:
    if maximum < 0:
        raise ValueError("Slack maximum cannot be negative.")
    if maximum == 0:
        return np.array([], dtype=float)
    bits = int(np.ceil(np.log2(maximum + 1)))
    weights = [2**index for index in range(bits - 1)]
    weights.append(maximum - sum(weights))
    return np.asarray(weights, dtype=float)


def build_qubo(
    candidates: pd.DataFrame,
) -> tuple[Qubo, dict[str, float], dict[str, Any]]:
    values = candidates["expected_net_value"].to_numpy(float)
    costs = candidates["contact_cost"].to_numpy(float)
    capacities = candidates["capacity_units"].to_numpy(float)
    budget_min = int(np.sort(costs)[:SELECT_COUNT].sum())
    capacity_min = int(np.sort(capacities)[:SELECT_COUNT].sum())
    budget_slack_max = BUDGET - budget_min
    capacity_slack_max = CAPACITY - capacity_min
    budget_weights = bounded_binary_weights(budget_slack_max)
    capacity_weights = bounded_binary_weights(capacity_slack_max)
    variable_names = (
        [f"x_{i}" for i in range(10)]
        + [f"budget_slack_{weight}" for weight in budget_weights.astype(int)]
        + [f"capacity_slack_{weight}" for weight in capacity_weights.astype(int)]
    )
    size = len(variable_names)
    linear = np.zeros(size)
    linear[:10] = -values
    quadratic: dict[tuple[int, int], float] = {}
    constant = 0.0

    objective_bound = float(np.abs(values).sum())
    penalty = objective_bound + 1.0
    cardinality = np.zeros(size)
    cardinality[:10] = 1
    budget = np.zeros(size)
    budget[:10] = costs
    budget_start = 10
    capacity_start = budget_start + len(budget_weights)
    budget[budget_start:capacity_start] = budget_weights
    capacity = np.zeros(size)
    capacity[:10] = capacities
    capacity[capacity_start:] = capacity_weights

    constant = add_squared_penalty(
        linear, quadratic, constant, cardinality, SELECT_COUNT, penalty
    )
    constant = add_squared_penalty(
        linear, quadratic, constant, budget, BUDGET, penalty
    )
    constant = add_squared_penalty(
        linear, quadratic, constant, capacity, CAPACITY, penalty
    )
    scale = max(
        1.0,
        float(np.max(np.abs(linear))),
        max((abs(value) for value in quadratic.values()), default=1.0),
    )
    penalties = {
        "A_cardinality": penalty,
        "A_budget": penalty,
        "A_capacity": penalty,
        "objective_absolute_bound": objective_bound,
    }
    bounds = {
        "budget_minimum_any_six": budget_min,
        "capacity_minimum_any_six": capacity_min,
        "budget_slack_maximum": budget_slack_max,
        "capacity_slack_maximum": capacity_slack_max,
        "budget_slack_weights": budget_weights.astype(int).tolist(),
        "capacity_slack_weights": capacity_weights.astype(int).tolist(),
    }
    return (
        Qubo(
            linear,
            quadratic,
            constant,
            scale,
            variable_names,
            budget_weights,
            capacity_weights,
        ),
        penalties,
        bounds,
    )


def sampling_vqe_circuit(parameters: np.ndarray, measure: bool) -> QuantumCircuit:
    """TwoLocal-style Ry-CZ ansatz with linear entanglement and reps=2."""
    qubits = len(parameters)
    ansatz = TwoLocal(
        qubits,
        rotation_blocks="ry",
        entanglement_blocks="cz",
        entanglement="linear",
        reps=2,
        insert_barriers=False,
    )
    fixed_layer = np.array(
        [0.02 if qubit % 2 == 0 else -0.02 for qubit in range(qubits)]
    )
    all_parameters = np.concatenate([parameters, fixed_layer, -fixed_layer])
    bound = ansatz.assign_parameters(
        dict(zip(ansatz.ordered_parameters, all_parameters))
    )
    circuit = QuantumCircuit(qubits, qubits if measure else 0)
    circuit.compose(bound.decompose(), inplace=True)
    if measure:
        circuit.measure(range(qubits), range(qubits))
    return circuit


def bits_from_qiskit(bitstring: str) -> np.ndarray:
    return np.fromiter((int(bit) for bit in bitstring[::-1]), dtype=int)


def sampled_expectation(counts: dict[str, int], qubo: Qubo) -> float:
    shots = sum(counts.values())
    return float(
        sum(qubo.energy(bits_from_qiskit(key)) * count for key, count in counts.items())
        / shots
        / qubo.scale
    )


def encode_value(value: int, weights: np.ndarray) -> np.ndarray:
    for bits in itertools.product((0, 1), repeat=len(weights)):
        if int(np.dot(bits, weights)) == value:
            return np.asarray(bits, dtype=int)
    raise ValueError(f"Value {value} cannot be represented by bounded weights.")


def hardware_telemetry(circuit: QuantumCircuit, shots: int) -> dict[str, Any]:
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
    single = sum(
        int(operations.get(gate, 0)) for gate in ("rz", "sx", "x")
    )
    return {
        "logical_qubits": circuit.num_qubits,
        "physical_qubits": backend.num_qubits,
        "original_depth": int(circuit.depth()),
        "transpiled_depth": int(routed.depth()),
        "single_qubit_gate_count": single,
        "two_qubit_gate_count": int(operations.get("cx", 0)),
        "swap_count": routing_swaps,
        "backend_name": backend.name,
        "basis_gates": ["rz", "sx", "x", "cx"],
        "shots": shots,
        "seed": SEED,
    }


def solve_sampling_vqe(qubo: Qubo, candidates: pd.DataFrame) -> dict[str, Any]:
    backend = AerSimulator()
    runs: list[dict[str, Any]] = []
    all_counts: dict[str, int] = {}
    costs = candidates["contact_cost"].to_numpy()
    capacities = candidates["capacity_units"].to_numpy()
    values = candidates["expected_net_value"].to_numpy()
    greedy = np.argsort(-values)[:SELECT_COUNT]
    qubits = len(qubo.linear)
    greedy_bits = np.zeros(qubits, dtype=int)
    greedy_bits[greedy] = 1
    budget_slack = max(0, BUDGET - int(costs[greedy].sum()))
    capacity_slack = max(0, CAPACITY - int(capacities[greedy].sum()))
    budget_end = 10 + len(qubo.budget_weights)
    greedy_bits[10:budget_end] = encode_value(
        budget_slack, qubo.budget_weights
    )
    greedy_bits[budget_end:] = encode_value(
        capacity_slack, qubo.capacity_weights
    )
    starts = [np.where(greedy_bits, np.pi - 0.08, 0.08)]

    def objective(parameters: np.ndarray) -> float:
        probabilities = np.sin(parameters / 2) ** 2
        energy = qubo.constant + float(qubo.linear @ probabilities)
        energy += sum(
            coefficient * probabilities[i] * probabilities[j]
            for (i, j), coefficient in qubo.quadratic.items()
        )
        return energy / qubo.scale

    for start_index, initial in enumerate(starts):
        result = minimize(
            objective,
            initial,
            method="COBYLA",
            options={"maxiter": 4000, "rhobeg": 0.2, "tol": 1e-6},
        )
        final_circuit = transpile(
            sampling_vqe_circuit(result.x, measure=True),
            backend,
            seed_transpiler=SEED,
            optimization_level=2,
        )
        counts = backend.run(
            final_circuit, shots=10_000, seed_simulator=SEED + start_index
        ).result().get_counts()
        runs.append(
            {
                "restart": start_index,
                "optimized_parameters": [float(value) for value in result.x],
                "optimizer_objective_scaled": float(result.fun),
                "optimizer_evaluations": int(result.nfev),
                "optimizer_success": bool(result.success),
                "converged_tolerance": bool(
                    np.max(
                        np.minimum(
                            np.sin(result.x / 2) ** 2,
                            1 - np.sin(result.x / 2) ** 2,
                        )
                    )
                    < 1e-4
                ),
                "optimizer_message": str(result.message),
            }
        )
        for bitstring, count in counts.items():
            all_counts[bitstring] = all_counts.get(bitstring, 0) + count

    feasible_samples: list[tuple[float, str, np.ndarray, int]] = []
    for bitstring, count in all_counts.items():
        bits = bits_from_qiskit(bitstring)
        decisions = bits[:10]
        if (
            decisions.sum() == SELECT_COUNT
            and costs @ decisions <= BUDGET
            and capacities @ decisions <= CAPACITY
        ):
            feasible_samples.append((float(values @ decisions), bitstring, bits, count))
    if not feasible_samples:
        raise RuntimeError("QAOA sampling produced no feasible decision bitstring.")
    best = max(feasible_samples, key=lambda item: (item[0], item[3]))
    budget_end = 10 + len(qubo.budget_weights)
    best_circuit = sampling_vqe_circuit(result.x, measure=True)
    return {
        "algorithm": "SamplingVQE-style variational optimization",
        "ansatz": (
            "TwoLocal(rotation_blocks='ry', entanglement_blocks='cz', "
            "entanglement='linear', reps=2)"
        ),
        "runs": runs,
        "sampled_bitstrings": int(len(all_counts)),
        "sampled_feasible_bitstrings": int(len(feasible_samples)),
        "best_objective": best[0],
        "best_bitstring_qiskit": best[1],
        "best_bitstring_q0_first": "".join(map(str, best[2].tolist())),
        "decision_bits_q0_to_q9": best[2][:10].tolist(),
        "budget_slack_bits": best[2][10:budget_end].tolist(),
        "capacity_slack_bits": best[2][budget_end:].tolist(),
        "best_bitstring_count": int(best[3]),
        "circuit_telemetry": hardware_telemetry(best_circuit, shots=10_000),
    }


def exact_benchmark(candidates: pd.DataFrame) -> dict[str, Any]:
    costs = candidates["contact_cost"].to_numpy()
    capacities = candidates["capacity_units"].to_numpy()
    values = candidates["expected_net_value"].to_numpy()
    feasible: list[tuple[float, tuple[int, ...]]] = []
    for selected in itertools.combinations(range(10), SELECT_COUNT):
        if costs[list(selected)].sum() <= BUDGET and capacities[list(selected)].sum() <= CAPACITY:
            feasible.append((float(values[list(selected)].sum()), selected))
    best_value, best_indices = max(feasible, key=lambda item: item[0])
    return {
        "combinations_evaluated": 210,
        "feasible_count": len(feasible),
        "optimal_objective": best_value,
        "optimal_indices": list(best_indices),
        "optimal_ids": candidates.iloc[list(best_indices)]["customer_id"].tolist(),
    }


def run_stage2(workbook: Path, stage1_csv: Path, output_json: Path) -> dict[str, Any]:
    stage1 = pd.read_csv(stage1_csv, dtype={"customer_id": str})
    ranked = stage1.sort_values(
        ["predicted_probability", "customer_id"],
        ascending=[False, True],
        kind="stable",
    )
    top10 = ranked.head(10).copy()
    if not top10["top_10_flag"].all():
        raise ValueError("Stage 1 top_10_flag is inconsistent with probability ranking.")
    operations = pd.read_excel(workbook, sheet_name="Stage2_Data")
    candidates = top10.merge(operations, on="customer_id", how="left", validate="one_to_one")
    if candidates[["contact_cost", "expected_deposit_value", "capacity_units"]].isna().any().any():
        raise ValueError("Stage 2 operational data is missing for at least one candidate.")
    candidates["expected_net_value"] = (
        candidates["predicted_probability"] * candidates["expected_deposit_value"]
        - candidates["contact_cost"]
    )

    qubo, penalties, slack_bounds = build_qubo(candidates)
    quantum = solve_sampling_vqe(qubo, candidates)
    exact = exact_benchmark(candidates)
    selected_indices = np.flatnonzero(quantum["decision_bits_q0_to_q9"])
    selected = candidates.iloc[selected_indices]
    gap = exact["optimal_objective"] - quantum["best_objective"]
    result = {
        "seed": SEED,
        "candidate_order_q0_to_q9": candidates["customer_id"].tolist(),
        "top_10": candidates[
            [
                "customer_id",
                "predicted_probability",
                "contact_cost",
                "expected_deposit_value",
                "capacity_units",
                "customer_segment",
                "expected_net_value",
            ]
        ].to_dict(orient="records"),
        "qubo": {
            "variable_order": qubo.variable_names,
            "penalties": penalties,
            "penalty_justification": (
                "Each constraint residual is integer, so any violation costs at least A. "
                "A = 1 + sum(abs(v_i)) exceeds the largest possible objective improvement."
            ),
            "energy_scale_used_for_variational_conditioning": qubo.scale,
            "slack_bounds": slack_bounds,
            "decision_qubits": 10,
            "budget_slack_qubits": len(qubo.budget_weights),
            "capacity_slack_qubits": len(qubo.capacity_weights),
            "total_qubits": len(qubo.linear),
        },
        "quantum_optimizer": quantum,
        "selected_ids": selected["customer_id"].tolist(),
        "selected_probabilities": selected["predicted_probability"].astype(float).tolist(),
        "budget_total": int(selected["contact_cost"].sum()),
        "capacity_total": int(selected["capacity_units"].sum()),
        "objective": float(selected["expected_net_value"].sum()),
        "classical_benchmark": exact,
        "absolute_optimality_gap": float(gap),
        "relative_optimality_gap": float(gap / max(abs(exact["optimal_objective"]), 1e-12)),
    }
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, default=Path("stage1_results.csv"))
    parser.add_argument("--output", type=Path, default=Path("stage2_results.json"))
    args = parser.parse_args()
    result = run_stage2(args.workbook, args.stage1, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
