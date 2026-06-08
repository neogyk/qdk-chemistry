import sys
sys.path.append("/home/oem/Desktop/Quantum/Unitary/qdk-chemistry/python/src/qdk_chemistry/algorithms/time_evolution/builder/")

import numpy as np
import pytest
import scipy

from zassenhaus import Zassenhaus, ZassenhausSettings
from qdk_chemistry.data import QubitHamiltonian, TimeEvolutionUnitary
from qdk_chemistry.data.time_evolution.containers.pauli_product_formula import PauliProductFormulaContainer

import pdb


hamiltonian = QubitHamiltonian(pauli_strings=["X", "Z"], coefficients=[1.0, 0.5])
builder = Zassenhaus(order=2)

result = builder.run(hamiltonian, time=0.1)
