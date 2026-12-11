"""Hard-constrained orthorhombic VASP relaxation, using only Python stdlib."""
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET


# Shared inner O, lower Ni, upper Ni, and signed displacement off the Ni line.
BRIDGES = ((36, 18, 12, 1), (37, 19, 13, -1),
           (38, 14, 16, 1), (39, 15, 17, -1))
# Each entry is (outer O, Ni center, shared inner O), zero-based.
APICAL = ((20, 12, 36), (23, 13, 37), (26, 14, 38), (25, 15, 39),
          (24, 16, 38), (27, 17, 39), (22, 18, 36), (21, 19, 37))
CELL_SCALE = 12.0
KBAR_PER_EV_A3 = 1602.1766208
DEFAULT_NELM = 60
MANAGED_INCAR_KEYS = {"ISTART", "ICHARG", "LWAVE", "LCHARG", "IBRION", "NSW"}


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def cross(x, y):
    return [x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]]


def norm(x):
    return math.sqrt(dot(x, x))


def plus(x, y, scale=1.0):
    return [a+scale*b for a, b in zip(x, y)]


@dataclass
class Poscar:
    species: str
    counts: tuple
    cell: list
    scaled: list

    def write(self, path, cell, scaled, title):
        vectors = [" ".join(f"{(length if i == j else 0):20.14f}" for j in range(3))
                   for i, length in enumerate(cell)]
        coordinate_lines = [" ".join(f"{v:20.14f}" for v in row) for row in scaled]
        lines = [title, "1.0", *vectors, self.species, " ".join(map(str, self.counts)),
                 "Direct", *coordinate_lines]
        path.write_text("\n".join(lines)+"\n", encoding="ascii")


def read_poscar(path):
    lines = path.read_text(encoding="ascii").splitlines()
    scale = float(lines[1])
    cell = [[scale*float(v) for v in row.split()] for row in lines[2:5]]
    counts = tuple(map(int, lines[6].split()))
    if lines[5].split() != ["La", "Ni", "O"] or counts != (12, 8, 28):
        raise ValueError("The pilot expects conventional La12Ni8O28 indexing")
    if not lines[7].strip().lower().startswith("d") or any(
            abs(cell[i][j]) > 1e-8 for i in range(3) for j in range(3) if i != j):
        raise ValueError("Expected an orthorhombic cell and direct coordinates")
    scaled = [list(map(float, row.split()[:3])) for row in lines[8:8+sum(counts)]]
    return Poscar(lines[5].strip(), counts, [cell[i][i] for i in range(3)], scaled)


class InvalidTiltPhase(ValueError):
    """Trial structure changed a signed apical tilt."""


class Geometry:
    def __init__(self, seed, theta):
        self.seed = seed
        self.theta = theta
        if not 150 <= theta <= 180:
            raise ValueError("The parameterization is configured for 150–180 degrees")
        self.bend_tan = math.tan(math.radians(180.0-theta))
        self.dependent = tuple(o for o, *_ in BRIDGES) + tuple(o for o, *_ in APICAL)
        self.upper_to_lower = {up: lo for _, lo, up, _ in BRIDGES}
        self.free = [(i, axis) for i in range(1, len(seed.scaled)) if i not in self.dependent
                     for axis in range(3) if axis != 0 or i not in self.upper_to_lower]
        mapped_nickel = set(self.upper_to_lower) | set(self.upper_to_lower.values())
        self.mapping_sensitive = [n for n, (i, _) in enumerate(self.free) if i in mapped_nickel]
        self.t_start = len(self.free)
        self.apical_start = self.t_start + len(BRIDGES)
        self.mapping_sensitive.extend(range(self.t_start, self.apical_start+len(APICAL)+3))
        self.apical_lengths = [
            norm(plus(self.cart(seed.cell, seed.scaled[o]), self.cart(seed.cell, seed.scaled[ni]), -1.0))
            for o, ni, _ in APICAL
        ]
        if any(not 1.5 < length < 2.8 for length in self.apical_lengths):
            raise ValueError("Unexpected seed apical oxygen mapping")
        self.bridge_scale = []
        self.fractions = []
        for o, lo, up, _ in BRIDGES:
            p, q, old = (self.cart(seed.cell, seed.scaled[i]) for i in (lo, up, o))
            d = plus(q, p, -1.0)
            self.bridge_scale.append(norm(d))
            self.fractions.append(dot(plus(old, p, -1.0), d)/dot(d, d))

    @staticmethod
    def cart(cell, scaled):
        return [x*a for x, a in zip(scaled, cell)]

    def parameters(self):
        return ([self.seed.scaled[i][axis]*self.seed.cell[axis] for i, axis in self.free]
                + [t*d for t, d in zip(self.fractions, self.bridge_scale)] + self.apical_lengths + [0.0]*3)

    def unpack(self, x):
        cell = [a*math.exp(y/CELL_SCALE) for a, y in zip(self.seed.cell, x[-3:])]
        scaled = [list(row) for row in self.seed.scaled]
        for n, (i, axis) in enumerate(self.free):
            scaled[i][axis] = x[n]/self.seed.cell[axis]
        # Both Ni endpoints share x so that the entire apical column lies
        # in the b-c plane, while their b and c coordinates remain free.
        for up, lo in self.upper_to_lower.items():
            scaled[up][0] = scaled[lo][0]
        for n, (o, lo, up, sign) in enumerate(BRIDGES):
            t = x[self.t_start+n]/self.bridge_scale[n]
            if not 0 < t < 1:
                raise ValueError("Inner oxygen left its Ni segment")
            p, q = (self.cart(cell, scaled[i]) for i in (lo, up))
            d = plus(q, p, -1.0)
            length = norm(d)
            axis = [v/length for v in d]
            transverse = plus([0.0, 1.0, 0.0], axis, -axis[1])
            scale = (2*t*(1-t)*self.bend_tan /
                     (1+math.sqrt(1+4*t*(1-t)*self.bend_tan**2)))
            pos = plus(plus(p, d, t), transverse, sign*scale*length/norm(transverse))
            scaled[o] = [y/a for y, a in zip(pos, cell)]
        for n, (o, ni, inner) in enumerate(APICAL):
            ni_pos = self.cart(cell, scaled[ni])
            toward_inner = plus(self.cart(cell, scaled[inner]), ni_pos, -1.0)
            length = x[self.apical_start+n]
            if length <= 0.0:
                raise ValueError("Outer apical bond length must stay positive")
            outer = plus(ni_pos, toward_inner, -length/norm(toward_inner))
            scaled[o] = [y/a for y, a in zip(outer, cell)]
        return cell, scaled

    def angles(self, cell, scaled):
        positions = [self.cart(cell, row) for row in scaled]
        values = []
        for o, lo, up, _ in BRIDGES:
            v, w = (plus(positions[i], positions[o], -1.0) for i in (lo, up))
            values.append(math.degrees(math.atan2(norm(cross(v, w)), dot(v, w))))
        return values

    def apical_angles(self, cell, scaled):
        positions = [self.cart(cell, row) for row in scaled]
        result = []
        for outer, ni, inner in APICAL:
            v, w = (plus(positions[o], positions[ni], -1.0) for o in (inner, outer))
            result.append(math.degrees(math.atan2(norm(cross(v, w)), dot(v, w))))
        return result

    def checked_angles(self, cell, scaled):
        bridges, apical = self.angles(cell, scaled), self.apical_angles(cell, scaled)
        if max(abs(a-self.theta) for a in bridges) > 1e-9:
            raise RuntimeError("Hard bridge-angle constraint lost")
        if max(abs(a-180.0) for a in apical) > 1e-9:
            raise RuntimeError("Hard trans apical-angle constraint lost")
        if max(abs(scaled[outer][0]-scaled[ni][0])*cell[0]
               for outer, ni, _ in APICAL) > 1e-9:
            raise RuntimeError("Apical tilt left the b direction")
        if any(sign*(scaled[o][1]-scaled[i][1]) <= 0.0
               for o, lo, up, sign in BRIDGES for i in (lo, up)):
            raise InvalidTiltPhase("Apical tilt left the opposite/b phase")
        return bridges, apical

    def gradient(self, x, forces, cell_gradient):
        cell, _ = self.unpack(x)
        frac_gradient = [[-f*a for f, a in zip(row, cell)] for row in forces]
        # The VASP stress accounts for changing the cell at fixed fractional
        # coordinates. Add the motion of constrained oxygen in fractional
        # coordinates separately, including for the three strain variables.
        lower_to_upper = {lo: up for up, lo in self.upper_to_lower.items()}
        for lo, up in lower_to_upper.items():
            frac_gradient[lo][0] += frac_gradient[up][0]
        g = ([frac_gradient[i][j]/self.seed.cell[j] for i, j in self.free]
             + [0.0]*len(self.dependent) + [v/CELL_SCALE for v in cell_gradient])
        step = 1e-5
        for idx in self.mapping_sensitive:
            left, right = list(x), list(x)
            left[idx] -= step
            right[idx] += step
            _, s_left = self.unpack(left)
            _, s_right = self.unpack(right)
            g[idx] += sum(dot(frac_gradient[o], plus(s_right[o], s_left[o], -1.0))/(2*step)
                          for o in self.dependent)
        return g


def write_incar(base_path, target_path, istart, icharg):
    kept = []
    for line in base_path.read_text(encoding="ascii").splitlines():
        key = re.split(r"[\s=]+", line.strip(), maxsplit=1)[0].upper()
        if key in MANAGED_INCAR_KEYS:
            continue
        kept.append(line)
    kept.extend([
        f"ISTART = {istart}",
        f"ICHARG = {icharg}",
        "LWAVE = .TRUE.",
        "LCHARG = .TRUE.",
        "IBRION = -1",
        "NSW = 0",
    ])
    if target_path.is_symlink():
        target_path.unlink()
    target_path.write_text("\n".join(kept)+"\n", encoding="ascii")


def parse_outcar(path, n_atoms):
    lines = path.read_text(encoding="ascii", errors="replace").splitlines()
    energy = None
    stress = None
    forces = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if "free  energy   TOTEN  =" in line:
            energy = float(line.split("=")[1].split()[0])
        elif line.lstrip().startswith("in kB"):
            vals = list(map(float, line.split()[2:8]))
            xx, yy, zz, xy, yz, zx = vals
            stress = [[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]
        elif "TOTAL-FORCE (eV/Angst)" in line:
            block = []
            for row in lines[i+2:i+2+n_atoms]:
                parts = row.split()
                if len(parts) < 6:
                    break
                block.append(list(map(float, parts[3:6])))
            if len(block) == n_atoms:
                forces = block
        i += 1
    if energy is None or stress is None or forces is None:
        raise RuntimeError(f"Could not parse energy, forces, and stress from {path}")
    return energy, forces, stress


def _nonempty(path):
    return path.exists() and path.stat().st_size > 0


def _unlink_if_exists(path):
    if path.is_symlink() or path.exists():
        path.unlink()


class Vasp:
    def __init__(self, model, folder, command):
        self.model = model
        self.folder = folder
        self.command = command
        self.eval_dir = folder/"evaluation"
        self.eval_dir.mkdir(exist_ok=True)
        for name in ("KPOINTS", "POTCAR"):
            dst = self.eval_dir/name
            if not dst.is_symlink() and not dst.exists():
                dst.symlink_to(Path("..")/name)
        _unlink_if_exists(self.eval_dir/"INCAR")
        self.count = 0

    @staticmethod
    def read_result(path):
        root = ET.parse(path).getroot()
        calculations = root.findall("calculation")
        if len(calculations) != 1:
            raise RuntimeError(f"Expected one VASP ionic configuration, found {len(calculations)}")
        final, = calculations

        def array(name):
            return [list(map(float, node.text.split()))
                    for node in final.findall(f"./varray[@name='{name}']/v")]

        energy = float(final.findtext("./energy/i[@name='e_fr_energy']"))
        nelm_text = root.findtext(".//i[@name='NELM']")
        nelm = int(nelm_text) if nelm_text and nelm_text.strip().isdigit() else DEFAULT_NELM
        return energy, array("forces"), array("stress"), len(final.findall("scstep")), nelm

    def _run_attempt(self, calc, istart, icharg, n_atoms):
        if istart == 1 and icharg == 0:
            _unlink_if_exists(calc/"CHGCAR")
        elif istart == 0 and icharg == 2:
            _unlink_if_exists(calc/"WAVECAR")
            _unlink_if_exists(calc/"CHGCAR")
        write_incar(self.folder/"INCAR", calc/"INCAR", istart, icharg)
        xml = calc/"vasprun.xml"
        outcar = calc/"OUTCAR"
        outcar_mtime = outcar.stat().st_mtime_ns if outcar.exists() else None
        _unlink_if_exists(xml)
        print(f"SCF {self.count} starting (ISTART={istart}, ICHARG={icharg})", flush=True)
        with (self.folder/"vasp.log").open("ab") as log:
            proc = subprocess.run(self.command, cwd=calc, stdout=log, stderr=subprocess.STDOUT, check=False)
        vasp_started = outcar.exists() and outcar.stat().st_mtime_ns != outcar_mtime
        if proc.returncode != 0:
            err = RuntimeError(f"VASP exited with code {proc.returncode}")
            err.vasp_started = vasp_started
            raise err
        energy, force, stress, scf_steps, nelm = self.read_result(xml)
        if scf_steps == 0 or scf_steps >= nelm:
            raise RuntimeError(f"Electronic convergence not confirmed after {scf_steps} SCF steps")
        if len(force) != n_atoms or len(stress) != 3 or any(len(row) != 3 for row in force+stress):
            raise RuntimeError("Incomplete VASP force or stress array")
        if not all(math.isfinite(v) for v in [energy]+[v for row in force+stress for v in row]):
            raise RuntimeError("Non-finite VASP energy, force, or stress")
        return energy, force, stress

    def evaluate(self, x):
        cell, scaled = self.model.unpack(x)
        self.model.checked_angles(cell, scaled)
        calc = self.eval_dir
        self.count += 1
        self.model.seed.write(calc/"POSCAR", cell, scaled, "LNO constrained bridge angles")
        has_wave = _nonempty(calc/"WAVECAR")
        has_chg = _nonempty(calc/"CHGCAR")
        if has_wave and has_chg:
            attempts = [(1, 1), (1, 0), (0, 2)]
        elif has_wave:
            attempts = [(1, 0), (0, 2)]
        else:
            attempts = [(0, 2)]

        last_err = None
        for idx, (istart, icharg) in enumerate(attempts):
            try:
                energy, force, stress = self._run_attempt(calc, istart, icharg, len(scaled))
                break
            except Exception as err:
                last_err = err
                if getattr(err, "vasp_started", True) is False:
                    raise last_err
                if idx + 1 < len(attempts):
                    next_istart, next_icharg = attempts[idx + 1]
                    print(f"SCF {self.count} retry with ISTART={next_istart}, ICHARG={next_icharg} ({err})",
                          flush=True)
                else:
                    raise last_err

        if self.count == 1 and not (self.folder/"OUTCAR.initial").exists():
            shutil.copy2(calc/"OUTCAR", self.folder/"OUTCAR.initial")
        volume = math.prod(cell)
        cell_gradient = [-volume*stress[i][i]/KBAR_PER_EV_A3 for i in range(3)]
        return energy, self.model.gradient(x, force, cell_gradient)


def lbfgs_direction(gradient, history):
    q, weights = list(gradient), []
    for s, y, inv in reversed(history):
        alpha = inv*dot(s, q)
        weights.append(alpha)
        q = plus(q, y, -alpha)
    scale = 0.15
    if history:
        s, y, _ = history[-1]
        scale = min(1.5, max(0.02, dot(s, y)/dot(y, y)))
    r = [scale*v for v in q]
    for (s, y, inv), alpha in zip(history, reversed(weights)):
        r = plus(r, s, alpha-inv*dot(y, r))
    return [-v for v in r]


def save_state(path, step, total, x, energy, g, history):
    tmp = path.with_suffix(".json.tmp")
    payload = dict(step=step, total=total, x=x, energy=energy, g=g, history=history)
    tmp.write_text(json.dumps(payload)+"\n", encoding="ascii")
    tmp.replace(path)


def optimize(evaluate, x, accepted, converged, state_path, initial_state=None, maxiter=40, maxeval=64):
    if initial_state is None:
        energy, g = evaluate(x)
        total = 1
        history = []
        start_step = 0
        accepted(0, total, x, energy, g)
        save_state(state_path, 0, total, x, energy, g, history)
    else:
        start_step = initial_state["step"]
        total = initial_state["total"]
        x = initial_state["x"]
        energy = initial_state["energy"]
        g = initial_state["g"]
        history = [tuple(item) for item in initial_state["history"]]

    def _try_line_search(direction, max_step, trials, allow_noise=False):
        nonlocal total
        largest = max(map(abs, direction))
        if largest <= 1e-14:
            return None
        rate = min(1.0, max_step/largest)
        best_noise = None
        for _ in range(trials):
            if total >= maxeval:
                return ("limit", None)
            trial = plus(x, direction, rate)
            try:
                new_energy, new_g = evaluate(trial)
            except InvalidTiltPhase:
                rate *= 0.5
                continue
            total += 1
            if new_energy <= energy + 1e-4*rate*dot(g, direction):
                return ("ok", (trial, new_energy, new_g))
            if allow_noise and new_energy <= energy + 5e-5:
                if best_noise is None or new_energy < best_noise[1]:
                    best_noise = (trial, new_energy, new_g)
            rate *= 0.5
        if allow_noise and best_noise is not None:
            return ("ok", best_noise)
        return None

    for step in range(start_step, maxiter+1):
        if step > start_step:
            accepted(step, total, x, energy, g)
            save_state(state_path, step, total, x, energy, g, history)
        if converged(x, g):
            return "converged"
        if step == maxiter:
            break
        direction = lbfgs_direction(g, history)
        if dot(g, direction) >= 0:
            history = []
            direction = lbfgs_direction(g, history)
        res = _try_line_search(direction, 0.12, 6, allow_noise=False)
        if res is None and history:
            print("L-BFGS line search stalled; resetting history to steepest descent", flush=True)
            history = []
            direction = lbfgs_direction(g, history)
            res = _try_line_search(direction, 0.06, 5, allow_noise=True)
        elif res is None:
            res = _try_line_search(direction, 0.03, 4, allow_noise=True)
        if res is None:
            return "line_search_failed"
        if res[0] == "limit":
            return "evaluation_limit"
        trial, new_energy, new_g = res[1]
        dx, dg = plus(trial, x, -1.0), plus(new_g, g, -1.0)
        curvature = dot(dx, dg)
        if curvature > 1e-12:
            history.append((dx, dg, 1.0/curvature))
            history = history[-8:]
        x, energy, g = trial, new_energy, new_g
    return "iteration_limit"


def load_resume_state(folder, model, x0):
    state_path = folder/"lbfgs_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="ascii"))
        status_path = folder/"status.json"
        if status_path.exists():
            prev_status = json.loads(status_path.read_text(encoding="ascii")).get("status")
            if prev_status == "line_search_failed":
                state["history"] = []
            status_path.unlink()
        print(f"Resuming from lbfgs_state.json step {state['step']} ({state['total']} SCF evaluations)",
              flush=True)
        return state
    hist_path = folder/"history.jsonl"
    outcar_init = folder/"OUTCAR.initial"
    if hist_path.exists() and outcar_init.exists():
        records = [json.loads(line) for line in hist_path.read_text(encoding="ascii").splitlines() if line.strip()]
        if len(records) == 1 and records[0]["step"] == 0:
            energy, forces, stress = parse_outcar(outcar_init, len(model.seed.scaled))
            cell, _ = model.unpack(x0)
            volume = math.prod(cell)
            cell_gradient = [-volume*stress[i][i]/KBAR_PER_EV_A3 for i in range(3)]
            g0 = model.gradient(x0, forces, cell_gradient)
            print(f"Recovered Step 0 from OUTCAR.initial (E={energy:.8f} eV); continuing from SCF 2",
                  flush=True)
            state = dict(step=0, total=1, x=x0, energy=energy, g=g0, history=[])
            save_state(state_path, 0, 1, x0, energy, g0, [])
            return state
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("theta", type=float)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path.cwd()
    model = Geometry(read_poscar(folder/"POSCAR.start"), args.theta)
    x = model.parameters()
    cell, scaled = model.unpack(x)
    bridges, apical = model.checked_angles(cell, scaled)
    if args.check:
        print(f"Initial cell {cell}; hard bridge angles {bridges}; hard trans apical angles {apical}")
        return
    command = shlex.split(os.environ.get("VASP_COMMAND", "srun --mpi=pmi2 vasp_std"))
    vasp = Vasp(model, folder, command)

    def residuals(params, g):
        lengths, _ = model.unpack(params)
        return max(map(abs, g[:-3])), max(map(abs, g[-3:]))*CELL_SCALE*KBAR_PER_EV_A3/math.prod(lengths)

    def accepted(step, total, params, energy, g):
        lengths, positions = model.unpack(params)
        angles, apical = model.checked_angles(lengths, positions)
        force, stress = residuals(params, g)
        state = dict(step=step, scf_evaluations=total, energy_free_eV=energy, cell_A=lengths,
                     bridge_angles_deg=angles, trans_apical_angles_deg=apical, max_reduced_force_eV_A=force,
                     max_reduced_stress_kbar=stress)
        temp = folder/"CONTCAR.constrained.tmp"
        model.seed.write(temp, lengths, positions, "LNO constrained bridge angles")
        temp.replace(folder/"CONTCAR.constrained")
        with (folder/"history.jsonl").open("a", encoding="ascii") as file:
            file.write(json.dumps(state)+"\n")
        print(json.dumps(state), flush=True)

    def converged(params, g):
        force, stress = residuals(params, g)
        return force <= 0.015 and stress <= 0.5

    initial_state = load_resume_state(folder, model, x)
    if initial_state is not None:
        vasp.count = initial_state["total"]
    status = optimize(vasp.evaluate, x, accepted, converged, folder/"lbfgs_state.json",
                      initial_state=initial_state)
    (folder/"status.json").write_text(json.dumps({"status": status})+"\n", encoding="ascii")
    print(status, flush=True)
    if status != "converged":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
