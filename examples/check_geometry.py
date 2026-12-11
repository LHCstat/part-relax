"""Check the exact constraints and chain rule without launching VASP."""
from pathlib import Path
import math
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from relax import APICAL, Geometry, read_poscar


class ConstrainedGeometryTest(unittest.TestCase):
    def test_bridge_angles_apical_angles_and_gradient(self):
        rng = random.Random(271)
        seed = read_poscar(HERE / "artificial" / "POSCAR.start")
        for target in (150.0, 167.5):
            with self.subTest(target=target):
                model = Geometry(seed, target)
                initial = model.parameters()
                trial = [value + rng.gauss(0, 0.025) for value in initial]
                for params in (initial, trial):
                    cell, scaled = model.unpack(params)
                    bridges, apical = model.checked_angles(cell, scaled)
                    self.assertEqual(len(bridges), 4)
                    self.assertEqual(len(apical), 8)
                    for angle in bridges:
                        self.assertAlmostEqual(angle, target, places=9)
                    for angle in apical:
                        self.assertAlmostEqual(angle, 180.0, places=9)
                    for outer, ni, inner in APICAL:
                        self.assertAlmostEqual(scaled[outer][0], scaled[ni][0], places=12)
                        self.assertAlmostEqual(scaled[inner][0], scaled[ni][0], places=12)

                # Synthetic energy with known force and strain derivatives.
                lengths, scaled = model.unpack(trial)
                bias = [[rng.uniform(-0.05, 0.05) for _ in range(3)] for _ in scaled]
                strain_gradient = (0.3, -0.9, 0.45)

                def energy(params):
                    cell, frac = model.unpack(params)
                    geom = sum((s - b)**2 for row, target_row in zip(frac, bias)
                               for s, b in zip(row, target_row))
                    return 0.5*geom + sum(g*math.log(l) for g, l in zip(strain_gradient, cell))

                force = [[-(s - b)/l for s, b, l in zip(row, target_row, lengths)]
                         for row, target_row in zip(scaled, bias)]
                calculated = model.gradient(trial, force, strain_gradient)
                step = 1e-5
                for axis, derivative in enumerate(calculated):
                    left, right = trial.copy(), trial.copy()
                    left[axis] -= step
                    right[axis] += step
                    self.assertAlmostEqual(derivative, (energy(right)-energy(left))/(2*step), places=7)


if __name__ == "__main__":
    unittest.main()
