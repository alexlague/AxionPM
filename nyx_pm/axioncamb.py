"""
Running axionCAMB from Python and reading what it produces.

axionCAMB (Hlozek, Grin, Marsh & Ferreira 2015; github.com/dgrin1/axionCAMB) is
CAMB extended with an ultralight-axion (FDM) component. This wrapper follows
the approach of the axionHMcode wrapper (github.com/SophieMLV/axionHMcode):
write a parameter file, run the executable, read the transfer functions.

Differences from that wrapper
-----------------------------
* We start from *your* ini file and change only the keys needed for initial
  conditions (listed in `prepare_ini`), so nothing else about your cosmology
  changes silently.
* Several output redshifts are requested at once, with file names written in
  axionCAMB's own `name(i)` syntax.

What axionCAMB writes (read from its source: equations_ppf.f90, outtransf)
-------------------------------------------------------------------------
Each transfer file has 9 columns:

    1 k/h [h/Mpc]   2 CDM   3 baryons   4 photons   5 massless nu
    6 massive nu    7 axions
    8 growth rate f = dln(delta)/dln(a) of CDM + baryons + axions (no massive nu)
    9 "total" matter

Transfer values are delta/k^2 (k in 1/Mpc), per unit primordial curvature.
Column 9 includes the axions ONLY IF m_ax >= 1.e-25 eV, a switch in the output
routine (the perturbation equations treat every mass the same). The literal
1.e-25 is single precision, 1.00000002e-25, so at exactly m_ax = 1e-25 eV the
axions are left out too; they enter only above that value (we checked:
column 9 equals the cold transfer function at 1e-25 and differs by up to 20%
at 1.02e-25 eV).
The `matterpower` files and the sigma8 axionCAMB prints are built from
column 9, so nyx_pm never uses any of the three: every species is built from
its own column with our own density weights.
"""

import os
import re
import resource
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TRANSFER_COLUMNS = ("k_h", "cdm", "baryon", "photon", "massless_nu", "massive_nu", "axion",
                    "growth_rate", "total")

# Omega_nu h^2 = sum(m_nu) / 93.14 eV  (standard CAMB relation)
EV_PER_OMEGA_NU_H2 = 93.14
FIDUCIAL_NEUTRINO_MASS_EV = 0.06


# =============================================================================
# Reading and writing ini files
# =============================================================================
def read_ini(path):
    """Read an axionCAMB/CAMB ini file into a dict {key: value string}, in file order.

    Handles `#` comments, blank lines, a line `END` (stops reading), and
    `INCLUDE(file)` / `DEFAULT(file)`, whose keys are used only where the main
    file does not define them (as axionCAMB does). Keys keep their spelling;
    look them up with `get_value`, which ignores case.
    """
    path = Path(path)
    params, includes = {}, []
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "END":
            break
        if line.upper().startswith(("INCLUDE(", "DEFAULT(")):
            includes.append(line[line.index("(") + 1:line.index(")")].strip())
            continue
        if "=" not in line:
            raise ValueError(f"{path}: cannot read line {raw_line!r}")
        key, value = (part.strip() for part in line.split("=", 1))
        if _find_key(params, key) is None:          # the first definition wins
            params[key] = value

    for include in includes:
        include_path = Path(include)
        if not include_path.exists():
            include_path = path.parent / include
        for key, value in read_ini(include_path).items():
            if _find_key(params, key) is None:
                params[key] = value
    return params


def write_ini(params, path):
    """Write {key: value} as `key = value` lines."""
    Path(path).write_text("".join(f"{key} = {value}\n" for key, value in params.items()))


def _find_key(params, key):
    """The spelling of `key` used in params (case-insensitive), or None."""
    wanted = key.replace(" ", "").lower()
    for existing in params:
        if existing.replace(" ", "").lower() == wanted:
            return existing
    return None


def get_value(params, key, default=None):
    """params[key], ignoring case and spaces in the key; `default` if absent."""
    existing = _find_key(params, key)
    if existing is None:
        if default is None:
            raise KeyError(f"axionCAMB ini file has no key {key!r}")
        return default
    return params[existing]


def set_value(params, key, value):
    """Set a key, replacing any existing spelling of it."""
    existing = _find_key(params, key)
    params[existing if existing is not None else key] = str(value)


def remove_keys(params, prefix):
    """Remove every key starting with `prefix` (case-insensitive), e.g. 'transfer_redshift('."""
    for key in [k for k in params if k.replace(" ", "").lower().startswith(prefix.lower())]:
        del params[key]


def _as_float(text):
    return float(text.replace("d", "e").replace("D", "e"))


def _as_bool(text):
    return text.strip().upper() in ("T", "TRUE", ".TRUE.", "1")


# =============================================================================
# Cosmology described by an ini file
# =============================================================================
@dataclass(frozen=True)
class AxionCAMBCosmology:
    """The parameters nyx_pm needs, read from an axionCAMB ini file.

    Density parameters are today's values; k_pivot is in 1/Mpc.
    """

    h: float
    Omega_c: float
    Omega_b: float
    Omega_ax: float
    Omega_nu: float
    m_ax: float
    A_s: float
    n_s: float
    n_run: float
    k_pivot: float

    @property
    def Omega_m(self):
        """All matter the simulation carries: CDM + baryons + axions (+ massive neutrinos)."""
        return self.Omega_c + self.Omega_b + self.Omega_ax + self.Omega_nu

    def primordial_power(self, k):
        """A_s (k/k_pivot)^(n_s - 1 + n_run/2 ln(k/k_pivot)), k in 1/Mpc (axionCAMB's ScalarPower)."""
        ln_ratio = np.log(k / self.k_pivot)
        return self.A_s * np.exp((self.n_s - 1) * ln_ratio + 0.5 * self.n_run * ln_ratio**2)


def cosmology_from_ini(params):
    """Read h, densities, axion mass and primordial spectrum from ini parameters."""
    if not _as_bool(get_value(params, "use_physical", "T")):
        raise ValueError("please use use_physical = T (ombh2, omch2, ... ) in the ini file")
    if abs(_as_float(get_value(params, "omk", "0"))) > 0:
        raise ValueError("nyx_pm needs a flat universe: set omk = 0")
    if _as_bool(get_value(params, "axion_isocurvature", "F")):
        raise ValueError("only adiabatic initial conditions are supported: set axion_isocurvature = F")

    h = _as_float(get_value(params, "hubble")) / 100
    Omega_b = _as_float(get_value(params, "ombh2")) / h**2
    if _as_bool(get_value(params, "use_axfrac", "F")):
        # axionCAMB: Omega_ax = axfrac * Omega_dm, Omega_c = (1 - axfrac) * Omega_dm
        Omega_dm = _as_float(get_value(params, "omdah2")) / h**2
        axfrac = _as_float(get_value(params, "axfrac"))
        Omega_ax, Omega_c = axfrac * Omega_dm, (1 - axfrac) * Omega_dm
    else:
        Omega_c = _as_float(get_value(params, "omch2")) / h**2
        Omega_ax = _as_float(get_value(params, "omaxh2")) / h**2

    return AxionCAMBCosmology(
        h=h, Omega_c=Omega_c, Omega_b=Omega_b, Omega_ax=Omega_ax,
        Omega_nu=_as_float(get_value(params, "omnuh2", "0")) / h**2,
        m_ax=_as_float(get_value(params, "m_ax")),
        A_s=_as_float(get_value(params, "scalar_amp(1)")),
        n_s=_as_float(get_value(params, "scalar_spectral_index(1)")),
        n_run=_as_float(get_value(params, "scalar_nrun(1)", "0")),
        k_pivot=_as_float(get_value(params, "pivot_scalar", "0.05")),
    )


# =============================================================================
# Preparing and running axionCAMB
# =============================================================================
def prepare_ini(params, redshifts, kmax_h_over_mpc, massive_neutrinos=False, k_per_logint=20):
    """Copy of `params` with the keys the initial conditions need.

    Changed keys:
      get_transfer = T; transfer_high_precision = T; transfer_kmax; transfer_k_per_logint;
      transfer_num_redshifts, transfer_redshift(i), transfer_filename(i), transfer_matterpower(i);
      output_root = nyxpm;
      get_scalar_cls, get_vector_cls, get_tensor_cls, do_lensing = F; do_nonlinear = 0
        (skips CMB work; transfer functions are unchanged);
      neutrino keys: no massive neutrinos, or one massive state of 0.06 eV
        (massive_neutrinos=True) added on top of the other densities.
    Everything else is kept as in `params`.

    Returns the new params and a list of human-readable notes on what changed.
    """
    new = dict(params)
    notes = []

    def change(key, value):
        old = get_value(new, key, default="(unset)")
        if str(old) != str(value):
            notes.append(f"{key}: {old} -> {value}")
        set_value(new, key, value)

    for key, value in (("get_transfer", "T"), ("get_scalar_cls", "F"), ("get_vector_cls", "F"),
                       ("get_tensor_cls", "F"), ("do_lensing", "F"), ("do_nonlinear", "0"),
                       ("transfer_high_precision", "T"), ("transfer_kmax", f"{kmax_h_over_mpc:.6g}"),
                       ("transfer_k_per_logint", str(k_per_logint)), ("output_root", "nyxpm")):
        change(key, value)

    if massive_neutrinos:
        for key, value in (("omnuh2", f"{FIDUCIAL_NEUTRINO_MASS_EV / EV_PER_OMEGA_NU_H2:.6g}"),
                           ("massive_neutrinos", "1"), ("massless_neutrinos", "2.046"),
                           ("nu_mass_eigenstates", "1"), ("nu_mass_fractions", "1"),
                           ("nu_mass_degeneracies", "0"), ("share_delta_neff", "T")):
            change(key, value)
    else:
        for key, value in (("omnuh2", "0"), ("massive_neutrinos", "0"), ("massless_neutrinos", "3.046")):
            change(key, value)

    # output redshifts: earliest first, as the axionHMcode wrapper does
    for prefix in ("transfer_redshift(", "transfer_filename(", "transfer_matterpower("):
        remove_keys(new, prefix)
    redshifts = sorted(redshifts, reverse=True)
    set_value(new, "transfer_num_redshifts", len(redshifts))
    for i, z in enumerate(redshifts, start=1):
        new[f"transfer_redshift({i})"] = f"{z:.10g}"
        new[f"transfer_filename({i})"] = f"transfer_{i}.dat"
        new[f"transfer_matterpower({i})"] = f"matterpower_{i}.dat"
    notes.append(f"output redshifts: {', '.join(f'{z:.6g}' for z in redshifts)}")
    return new, notes


@dataclass
class AxionCAMBRun:
    """Everything produced by one axionCAMB run.

    transfer[z] is a dict {column name: array} for each output redshift z
    (column names: TRANSFER_COLUMNS; "k" is added in 1/Mpc).
    """

    cosmology: AxionCAMBCosmology
    redshifts: list
    transfer: dict
    a_osc: float
    neutrino_mass_eV: float
    workdir: Path
    ini_path: Path
    log_path: Path
    notes: list = field(default_factory=list)


def _unlimited_stack():
    """CAMB keeps large arrays on the stack and crashes with the default 8 MB limit."""
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))


def run_axioncamb(ini_file, camb_executable, redshifts, kmax_h_over_mpc, workdir=None,
                  massive_neutrinos=False, threads=None):
    """Run axionCAMB on a modified copy of `ini_file` and read its transfer functions.

    Parameters
    ----------
    ini_file : path of your axionCAMB ini file (cosmology, axion, primordial spectrum).
    camb_executable : path of the compiled axionCAMB program (usually called `camb`).
    redshifts : output redshifts wanted.
    kmax_h_over_mpc : largest k to compute, in h/Mpc.
    workdir : folder for the ini, log and outputs (kept afterwards). Default: a new
        folder `axioncamb_<random>` in the current directory.
    massive_neutrinos : False -> no massive neutrinos; True -> one of 0.06 eV.
    threads : OpenMP threads for axionCAMB (default: nyx_pm.get_num_threads()).
    """
    params = read_ini(ini_file)
    new_params, notes = prepare_ini(params, redshifts, kmax_h_over_mpc, massive_neutrinos)
    cosmology = cosmology_from_ini(new_params)

    workdir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="axioncamb_", dir="."))
    workdir.mkdir(parents=True, exist_ok=True)
    ini_path = workdir / "nyx_pm_axioncamb.ini"
    log_path = workdir / "axioncamb.log"
    write_ini(new_params, ini_path)

    if threads is None:
        from .parallel import get_num_threads
        threads = get_num_threads()
    environment = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_STACKSIZE="512M")
    result = subprocess.run([str(Path(camb_executable).resolve()), ini_path.name], cwd=workdir,
                            capture_output=True, text=True, env=environment, preexec_fn=_unlimited_stack)
    log_path.write_text(result.stdout + "\n--- stderr ---\n" + result.stderr)

    sorted_z = sorted(redshifts, reverse=True)
    files = [workdir / f"nyxpm_transfer_{i}.dat" for i in range(1, len(sorted_z) + 1)]
    if result.returncode != 0 or not all(f.exists() for f in files):
        raise RuntimeError(f"axionCAMB failed (exit code {result.returncode}); see {log_path}")

    transfer = {}
    for z, path in zip(sorted_z, files):
        table = read_transfer_file(path)
        table["k"] = table["k_h"] * cosmology.h            # 1/Mpc
        transfer[z] = table

    return AxionCAMBRun(cosmology=cosmology, redshifts=sorted_z, transfer=transfer,
                        a_osc=_parse_number(result.stdout, r"a_osc\s*=\s*(\S+)"),
                        neutrino_mass_eV=_parse_number(result.stdout, r"m_nu=\s*(\S+)\s*eV", default=0.0),
                        workdir=workdir, ini_path=ini_path, log_path=log_path, notes=notes)


def read_transfer_file(path):
    """Read a 9-column axionCAMB transfer file into {column name: array}."""
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] != len(TRANSFER_COLUMNS):
        raise ValueError(f"{path}: expected {len(TRANSFER_COLUMNS)} columns (axionCAMB format)")
    return {name: data[:, i] for i, name in enumerate(TRANSFER_COLUMNS)}


def _parse_number(text, pattern, default=None):
    match = re.search(pattern, text)
    if match is None:
        if default is None:
            raise RuntimeError(f"could not find {pattern!r} in the axionCAMB output")
        return default
    return _as_float(match.group(1))
