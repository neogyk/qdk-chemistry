"""QDK/Chemistry implementation of the Zassenhaus expansion Builder.

Refferences:
F. Casas, A. Murua, and M. Nadinic, Efficient computation of the Zassenhaus formula, Comput. Phys. Commun. 183, 2386 (2012) [arXiv:1204.0389].
A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, and S. Zhu, Theory of Trotter error with commutator scaling, Phys. Rev. X 11, 011020 (2021) [arXiv:1912.08854].
R. M. Wilcox, Exponential operators and parameter differentiation in quantum physics, J. Math. Phys. 8, 962 (1967).


"""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pdb
from qdk_chemistry.algorithms.time_evolution.builder.base import TimeEvolutionBuilder
from qdk_chemistry.data import PauliOperator, QubitHamiltonian, Settings, TimeEvolutionUnitary
from qdk_chemistry.data.time_evolution.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)

__all__: list[str] = ["Zassenhaus", "ZassenhausSettings"]


class ZassenhausSettings(Settings):
    """Settings for Zassenhaus expansion builder."""

    def __init__(self):
        """Initialize ZassenhausSettings with default values.

        Attributes:
            order: Expansion order p (>=2); correction terms through O(t^p) are included.
            split_index: Index at which to split Hamiltonian terms into groups A (indices < split)
                and B (indices >= split). -1 means split at the midpoint.
            tolerance: Absolute tolerance for filtering small coefficients.

        """
        super().__init__()
        self._set_default("order", "int", 2, "Expansion order p (>=2).")
        self._set_default(
            "split_index",
            "int",
            -1,
            "Split index for Hamiltonian partitioning (-1 = midpoint).",
        )
        self._set_default("tolerance", "float", 1e-12, "Absolute tolerance for filtering small coefficients.")


class Zassenhaus(TimeEvolutionBuilder):
    """Zassenhaus expansion builder for Hamiltonian simulation.

    Approximates exp(-iHt) via the Zassenhaus product formula, splitting
    H = A + B and constructing explicit commutator-correction factors
    through the configured order p:


        exp(A+B) = exp(A)exp(B)Product(exp(C_n(A, B)))
                    ...
    The operator-norm error scales as O(t^(p+1)).
    """

    def __init__(self, order: int = 2, split_index: int = -1, tolerance: float = 1e-12):
        """Initialize Zassenhaus builder.

        Args:
            order: Expansion order p (>= 2, <= 4). Determines how many commutator-correction
                factors are included; the global error is O(t^(p+1)). Defaults to 2.
            split_index: Index at which to partition Hamiltonian terms into two groups.
                Group A receives indices < split_index, group B receives the rest.
                -1 (default) splits at the midpoint.
            tolerance: Absolute threshold for filtering small coefficients. Defaults to 1e-12.

        """
        super().__init__()
        self._settings = ZassenhausSettings()
        self._settings.set("order", order)
        self._settings.set("split_index", split_index)
        self._settings.set("tolerance", tolerance)

    @staticmethod
    def _pauli_label_to_map(label: str) -> dict[int, str]:
        """Translate a Pauli label to a mapping ``qubit -> {X, Y, Z}``.

        Args:
            label: Pauli string label in little-endian ordering.

        Returns:
            Dictionary assigning each non-identity qubit index to its Pauli axis.

        """
        mapping: dict[int, str] = {}
        for index, char in enumerate(reversed(label)):  # reversed: right-most char -> qubit 0
            if char != "I":
                mapping[index] = char
        return mapping
    
    def _commutator(self, A:PauliOperator, B:PauliOperator, degree) -> PauliOperator:
        if degree == 0:
            return B
        elif degree==1:
            return A*B - B*A        
        else: 
            self._commutator(A, self._commutator(A, B, degree-1))    
        
    def _compute_fn(self, A, B, i, j):
        """
        f1,k =Xk j=1 (−1)k j!(k − j)!adk−j Y adj XY

        fn,k = [k/n] X]−1 j=0 (−1)j j! adj Cn fn−1,k−nj
        """   
        if i==1:
            #Sum over the commutation relationship:
            return self._commutator(A, self._commutator(A, B))
        else:
            #Sum over the communation relationship:
            return self._commutator(A, self._compute_fn(A, B, i,j))
    
    def c(self, A, B, n_order:int):
        """
        Based on this: https://arxiv.org/pdf/1204.0389
        #https://arxiv.org/pdf/2505.09441v1
         
         Define f1,k by eq. (2.12)
            Cn = (1/n) f1,n−1, n = 2, 3, 4
          Define fn,k n ≥ 2, k ≥ n by eq. (2.13)
            Cn = (1/n)f[(n−1)/2],n−1 n ≥ 5
        """
        if n_order in [2,3,4]:
            return self._compute_fn(A, B, 1, n_order)
        elif n_order>=5:
            mod = (n_order-1)//2
            return self._compute_fn(A, B, mod, n_order-1)
        
    def _compute_zassehouse(self,  qubit_hamiltonian,n_order=2):
        A,B = self._split_hamiltonian(qubit_hamiltonian)
        return self.c(A, B, n_order=n_order)

    def _run_impl(self, qubit_hamiltonian: QubitHamiltonian, time: float) -> TimeEvolutionUnitary:
        """Construct the time evolution unitary using the Zassenhaus expansion.
           In this implementation we are following this formulation of algorithm:
                1.for order n=2,3,4 C_n = 1/n f_{1,n-1}
                2.

        Args:
            qubit_hamiltonian: The qubit Hamiltonian to be used in the construction.
            time: The total evolution time.

        Returns:
            TimeEvolutionUnitary: The time evolution unitary built by the Zassenhaus expansion.

        Raises:
            ValueError: If order < 2 or the Hamiltonian is non-Hermitian.
            NotImplementedError: If order > 4.

        """
        order = self._settings.get("order")
        num_qubits = qubit_hamiltonian.num_qubits
        if order < 2:
            raise ValueError(f"Zassenhaus expansion requires order >= 2, got {order}.")
        if order > 4:
            raise NotImplementedError("Zassenhaus expansion is implemented for orders 2, 3, and 4 only.")

        if not qubit_hamiltonian.is_hermitian():
            raise ValueError("Non-Hermitian Hamiltonian: coefficients have nonzero imaginary parts.")
        terms = self._compute_zassehouse(qubit_hamiltonian)
        print(terms)
        container = PauliProductFormulaContainer(
            step_terms=terms,
            step_reps=1,
            num_qubits=num_qubits,
        )
        return TimeEvolutionUnitary(container=container)
    

    def _split_hamiltonian(self, qubit_hamiltonian: QubitHamiltonian) -> tuple[PauliOperator, PauliOperator]:
        """Split the Hamiltonian into two PauliOperator groups A and B.

        Args:
            qubit_hamiltonian: The Hamiltonian to split.

        Returns:
            Tuple (A_op, B_op) of PauliOperators for the two groups.

        """
        pdb.set_trace()
        pauli_strings = list(qubit_hamiltonian.pauli_strings)
        coefficients = np.array(list(qubit_hamiltonian.coefficients), dtype=float)
        n = len(pauli_strings)
        split = self._settings.get("split_index")
        if split < 0 or split >= n:
            split = max(1, n // 2)
        split = max(1, min(split, n - 1))

        @staticmethod
        def _build_pauli_op(pauli_strings: list[str], coefficients: np.ndarray) -> PauliOperator:
            """Build a PauliOperator from Pauli strings and real coefficients.

            Pauli strings use the convention label[i] = qubit i (leftmost = qubit 0).
            Pure-identity terms are skipped.

            Args:
                pauli_strings: Pauli string labels.
                coefficients: Real coefficient for each label.

            Returns:
                PauliOperator representing the weighted sum of Pauli terms.

            Raises:
                ValueError: If all terms are pure identity.

            """
            op: PauliOperator | None = None
            for label, coeff in zip(pauli_strings, coefficients, strict=True):
                term: PauliOperator | None = None
                for i, ch in enumerate(label):
                    if ch == "I":
                        continue
                    single = getattr(PauliOperator, ch)(i)
                    term = single if term is None else term * single
                if term is None:
                    continue  # Pure identity — no rotation contribution
                scaled = float(coeff) * term
                op = scaled if op is None else op + scaled
            if op is None:
                raise ValueError("All Hamiltonian terms are pure identity.")
            return op
        A = _build_pauli_op(pauli_strings[:split], coefficients[:split])
        B = _build_pauli_op(pauli_strings[split:], coefficients[split:])
        return A, B

    @staticmethod
    def _commutator(A: PauliOperator, B: PauliOperator) -> PauliOperator:
        """Compute commutator between the operators A and B."""
        return (A * B - B * A).distribute().simplify()

    @staticmethod
    def _leading_terms(
        op: PauliOperator,
        num_qubits: int,
        time: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Convert a Hermitian PauliOperator to leading-order ExponentiatedPauliTerms.

        Produces exp(-i h_k t P_k) for each real coefficient h_k.

        Args:
            op: Hermitian PauliOperator with real Pauli coefficients.
            num_qubits: Total number of qubits.
            time: Evolution time.
            atol: Absolute tolerance for filtering.

        Returns:
            List of ExponentiatedPauliTerms.

        """
        terms: list[ExponentiatedPauliTerm] = []
        for coeff, label in op.to_canonical_terms(num_qubits):
            c = complex(coeff).real
            if abs(c) < atol:
                continue
            mapping = {i: ch for i, ch in enumerate(label) if ch != "I"}
            if not mapping:
                continue
            terms.append(ExponentiatedPauliTerm(pauli_term=mapping, angle=c * time))
        return terms

    @staticmethod
    def _pauli_label_to_map(label: str) -> dict[int, str]:
        """Translate a Pauli label to a mapping ``qubit -> {X, Y, Z}``.

        Args:
            label: Pauli string label in little-endian ordering.

        Returns:
            Dictionary assigning each non-identity qubit index to its Pauli axis.

        """
        mapping: dict[int, str] = {}
        for index, char in enumerate(reversed(label)):  # reversed: right-most char -> qubit 0
            if char != "I":
                mapping[index] = char
        return mapping
    
    @staticmethod
    def _anti_hermitian_to_terms(
        op: PauliOperator,
        num_qubits: int,
        scale: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Convert exp(scale * op) to ExponentiatedPauliTerms for anti-Hermitian op.

        For each Pauli P_k with purely imaginary coefficient i*beta_k in op:
            exp(scale * i*beta_k * P_k) = exp(-i * (-scale*beta_k) * P_k)
            → angle = -scale * Im(coeff_k)

        Args:
            op: Anti-Hermitian PauliOperator (purely imaginary Pauli coefficients).
            num_qubits: Total number of qubits.
            scale: Scalar multiplier (incorporates the t^n/n! prefactor).
            atol: Absolute tolerance for filtering small angles.

        Returns:
            List of ExponentiatedPauliTerms.

        """
        terms: list[ExponentiatedPauliTerm] = []
        for coeff, label in op.to_canonical_terms(num_qubits):
            angle = -scale * complex(coeff).imag
            if abs(angle) < atol:
                continue
            mapping = {i: ch for i, ch in enumerate(label) if ch != "I"}
            if not mapping:
                continue
            terms.append(ExponentiatedPauliTerm(pauli_term=mapping, angle=angle))
        return terms

    @staticmethod
    def _hermitian_to_terms(
        op: PauliOperator,
        num_qubits: int,
        scale: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Convert exp(i * scale * op) to ExponentiatedPauliTerms for Hermitian op.

        For each Pauli P_k with real coefficient g_k in op:
            exp(i * scale * g_k * P_k) = exp(-i * (-scale*g_k) * P_k)
            → angle = -scale * Re(coeff_k)

        Args:
            op: Hermitian PauliOperator (real Pauli coefficients).
            num_qubits: Total number of qubits.
            scale: Scalar multiplier (incorporates the t^n/n! prefactor).
            atol: Absolute tolerance for filtering small angles.

        Returns:
            List of ExponentiatedPauliTerms.

        """
        terms: list[ExponentiatedPauliTerm] = []
        for coeff, label in op.to_canonical_terms(num_qubits):
            angle = -scale * complex(coeff).real
            if abs(angle) < atol:
                continue
            mapping = {i: ch for i, ch in enumerate(label) if ch != "I"}
            if not mapping:
                continue
            terms.append(ExponentiatedPauliTerm(pauli_term=mapping, angle=angle))
        return terms

    def name(self) -> str:
        """Return the name of the time evolution unitary builder."""
        return "zassenhaus"

    def type_name(self) -> str:
        """Return time_evolution_builder as the algorithm type name."""
        return "time_evolution_builder"


if __name__ == "__main__":
    #Define Hamiltonian

    #Run the evolution 

    #Compare and test it with the inverse formula;