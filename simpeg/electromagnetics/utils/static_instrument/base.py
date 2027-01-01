import numpy as np
import os
from matplotlib import pyplot as plt
from discretize import TensorMesh

from simpeg import maps
from simpeg.electromagnetics import time_domain as tdem
import libaarhusxyz
import pandas as pd

import numpy as np
from scipy.spatial import cKDTree, Delaunay
import os, tarfile
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from discretize import TensorMesh, SimplexMesh

from simpeg.utils import mkvc
from simpeg import (
    maps, data, data_misfit, inverse_problem, regularization, optimization,
    directives, inversion, utils
    )

from simpeg.utils import mkvc
import simpeg.electromagnetics.time_domain as tdem
import simpeg.electromagnetics.utils.em1d_utils
from simpeg.electromagnetics.utils.em1d_utils import get_vertical_discretization_time
from simpeg.electromagnetics.utils.doi_utils import doi_christiansen_auken
from simpeg.regularization import LaterallyConstrained

from .thickness import build_log_spaced_layer_thick
from .schedules import (
    BetaFloor,
    MisfitDrivenBetaSchedule,
    RecordBeta,
    RelativeNormChangeStop,
    StartingBeta,
)
from .smoothness import (
    LENGTH_SCALE_GROUP, crs_unit, inline_links, otherline_links, resolve_pair)
from .utils import (detect_cpu_availability, describe_layers, lateral_median, layer_tops,
                    load_start_models, match_soundings, median_line_spacing,
                    sounding_keys, start_model_resistivity)

import warnings

from pymatsolver import SolverLU
# pymatsolver's Pardiso imports without pydiso but fails when used, so ask
# AvailableSolvers whether it works here (it needs pydiso: x86-64 with MKL).
try:
    from pymatsolver import AvailableSolvers, PardisoSolver
    PARDISO_AVAILABLE = bool(AvailableSolvers.get("Pardiso", False))
except ImportError:
    PardisoSolver, PARDISO_AVAILABLE = None, False
print("pymatsolver Pardiso available" if PARDISO_AVAILABLE
      else "pymatsolver Pardiso not available, only the default (spLU) solver")

try:
    from kneed import KneeLocator
except ImportError:
    KneeLocator = None

import scipy.stats
import copy
import re
import typing

from . import xyzfilter
from .schedules import TargetMisfitInUse


# ── which forward a system uses, by default ─────────────────────────────────
#: The values ``simulation__forward``, ``simulation__device`` and
#: ``simulation__dtype`` accept; the first of each is the default.
SIMULATION_FORWARDS = ("simpeg", "anemone")
SIMULATION_DEVICES = ("cpu", "cuda", "mps")
SIMULATION_DTYPES = ("float64", "float32", "mixed")


def simulation_defaults(environ=None):
    """Defaults of the parameters that choose the forward, from the environment.

    An environment (a container image) built for one forward sets these
    variables in its build recipe. The parameters then default to them, so the
    environment's form shows them and a job that does not set them uses them.
    A parameter given explicitly always wins.

    ======================================  ==========================  =========
    variable                                parameter                   if unset
    ======================================  ==========================  =========
    ``YMERFLOW_SIMULATION_FORWARD``         ``simulation__forward``     simpeg
    ``YMERFLOW_SIMULATION_DEVICE``          ``simulation__device``      cpu
    ``YMERFLOW_SIMULATION_DTYPE``           ``simulation__dtype``       float64
    ``YMERFLOW_SIMULATION_BATCH_SIZE``      ``simulation__batch_size``  0
    ======================================  ==========================  =========

    Parameters
    ----------
    environ : mapping, optional
        Where to read the variables; ``os.environ`` by default.

    Returns
    -------
    dict
        ``forward``, ``device`` and ``dtype`` (str) and ``batch_size`` (int,
        soundings per call; 0 means the backend's own default).

    Raises
    ------
    ValueError
        If a variable is set to a value its parameter does not accept. A
        variable that is set but empty counts as unset.
    """
    environ = os.environ if environ is None else environ

    def read(name):
        # set but empty or blank counts as unset
        value = (environ.get("YMERFLOW_SIMULATION_" + name) or "").strip()
        return value or None

    defaults = {}
    for key, choices in (("forward", SIMULATION_FORWARDS),
                         ("device", SIMULATION_DEVICES),
                         ("dtype", SIMULATION_DTYPES)):
        value = read(key.upper())
        if value is None:
            value = choices[0]
        if value not in choices:
            raise ValueError(
                "YMERFLOW_SIMULATION_%s is %r; it must be one of %s."
                % (key.upper(), value, ", ".join(choices)))
        defaults[key] = value

    batch_size = read("BATCH_SIZE")
    if batch_size is None:
        defaults["batch_size"] = 0
    else:
        if not batch_size.isdigit():
            raise ValueError(
                "YMERFLOW_SIMULATION_BATCH_SIZE is %r; it must be a whole "
                "number of soundings, 0 or more." % batch_size)
        defaults["batch_size"] = int(batch_size)
    return defaults


# Read once, when this module is imported: the class attributes below take
# their defaults from it, and the platform reads its forms off those attributes.
_SIMULATION_DEFAULTS = simulation_defaults()


class XYZClusterer:
    """Cluster AEM soundings by data similarity to build a clustered start model.

    Takes a filtered XYZ object (``system.xyz``) and produces per-cluster
    representative soundings that can be inverted cheaply before the full
    inversion starts.  K is selected automatically via the Kneedle algorithm
    (requires the *kneed* package).

    Parameters
    ----------
    xyz : FilteredXYZ
        The (filtered) sounding data — pass ``system.xyz``.
    k_range : iterable of int
        K values to scan when choosing the number of clusters.
    random_seed : int or None
        Random seed for K-means reproducibility.
    valid_gate_threshold : float
        Gates present in fewer than this fraction of soundings are excluded
        from the feature vector.
    """

    def __init__(self, xyz, k_range=range(2, 20),
                 random_seed=None, valid_gate_threshold=0.5):
        self.xyz = xyz
        self.k_range = k_range
        # Falsy (0 / None) means random initialization, matching the
        # directives__beta__seed convention (base.py make_directives).
        self.random_seed = random_seed or None
        self.valid_gate_threshold = valid_gate_threshold
        self.cluster_ids_ = None
        self.n_clusters_ = None

    def build_feature_matrix(self):
        """Return z-scored ``(n_soundings, n_features)`` matrix for K-means.

        Features: ``log|data|`` for gates present in ≥ threshold of soundings,
        plus flight altitude.  NaN entries are zero-filled after scaling.
        """
        data_arrays = [
            df.values.astype(float)
            for col, df in sorted(self.xyz.layer_data.items())
            if re.match(r'^dbdt_ch\d+gt$', col)
        ]
        if not data_arrays:
            raise ValueError("No dbdt_ch*gt columns found; cannot build feature matrix")
        data_2d = np.hstack(data_arrays)

        valid_gates = np.mean(~np.isnan(data_2d), axis=0) >= self.valid_gate_threshold
        data_2d = data_2d[:, valid_gates]

        with np.errstate(divide='ignore', invalid='ignore'):
            log_data = np.where(data_2d != 0, np.log(np.abs(data_2d)), np.nan)

        altitude = self.xyz.flightlines[self.xyz.alt_column].values.astype(float).reshape(-1, 1)
        features = np.hstack([log_data, altitude])

        mean = np.nanmean(features, axis=0)
        std = np.nanstd(features, axis=0)
        std[std == 0] = 1.0
        return np.where(np.isnan((features - mean) / std), 0.0, (features - mean) / std)

    def _select_k(self, features):
        """Run K-means over k_range, apply Kneedle, return optimal K."""
        from sklearn.cluster import KMeans
        if KneeLocator is None:
            raise ImportError("kneed package required for cluster count auto-detection: pip install kneed")
        k_list = list(self.k_range)
        inertias = [
            KMeans(n_clusters=k, random_state=self.random_seed, n_init=10).fit(features).inertia_
            for k in k_list
        ]
        return KneeLocator(k_list, inertias, curve='convex', direction='decreasing').knee

    def fit(self):
        """Detect K via Kneedle, run K-means, store results; return cluster_ids."""
        from sklearn.cluster import KMeans
        features = self.build_feature_matrix()
        k = self._select_k(features)
        print(f"Clustering: kneedle selected K={k}")
        km = KMeans(n_clusters=k, random_state=self.random_seed, n_init=10)
        km.fit(features)
        self.cluster_ids_ = km.labels_
        self.n_clusters_ = k
        self.medoid_indices_ = self.find_medoids(features)
        return self.cluster_ids_

    def find_medoids(self, features):
        """Return the index (into self.xyz / features rows) of the medoid per cluster.

        The medoid is the actual sounding that minimises mean distance to all
        other cluster members in feature space.  Returns an int array of length
        n_clusters_ where entry k is the sounding index for cluster k.
        """
        medoids = np.zeros(self.n_clusters_, dtype=int)
        for k in range(self.n_clusters_):
            mask = self.cluster_ids_ == k
            cluster_features = features[mask]
            global_indices = np.where(mask)[0]
            diffs = cluster_features[:, np.newaxis, :] - cluster_features[np.newaxis, :, :]
            dists = np.sqrt((diffs ** 2).sum(axis=2))
            local_idx = dists.mean(axis=1).argmin()
            medoids[k] = global_indices[local_idx]
        return medoids

    def cluster_models_to_startmodel(self, cluster_l2, thicknesses, n_soundings, default_res,
                                     raw_medoid_indices=None):
        """Map cluster inverted resistivities into a ``(n_soundings * n_layers,)`` start model.

        Must call ``fit()`` first.  raw_medoid_indices maps cluster k to its row
        in cluster_l2 (needed when cluster_l2 spans the full dataset after unfilter).
        """
        n_layers = len(thicknesses) + 1
        startmodel = np.full(n_soundings * n_layers, np.log(1.0 / default_res))
        if 'resistivity' not in cluster_l2.layer_data:
            return startmodel
        cluster_res = cluster_l2.layer_data['resistivity'].values
        for i, k in enumerate(self.cluster_ids_):
            row = raw_medoid_indices[int(k)] if raw_medoid_indices is not None else int(k)
            res_k = cluster_res[row]
            valid = np.isfinite(res_k) & (res_k > 0)
            fallback = np.full_like(res_k, default_res)
            startmodel[i * n_layers:(i + 1) * n_layers] = np.log(1.0 / np.where(valid, res_k, fallback))
        return startmodel


class Simulation1DLayeredStitchedFastCoeff(tdem.Simulation1DLayeredStitched):
    """Stitched 1D TEM simulation that builds the per-sounding forward
    coefficients by an EXACT single-reference rescale over source height.

    v022's stitched forward pre-computes, per sounding, the model-independent
    Hankel/DLF transform coefficients ``(lambs, unique_lambs, inv_lambs, C0s,
    C1s, W)`` (see ``Simulation1DLayered.get_hankel_coefficients`` /
    ``base_1d._compute_hankel_coefficients``).  For a fixed system geometry
    (offset, waveform, gate times — constant across a survey) the ONLY
    per-sounding variation is the analytic vertical factor ``exp(-lambd*(z+h))``
    that multiplies ``C0s``/``C1s``; ``lambs``/``unique_lambs``/``inv_lambs``/``W``
    are identical for every sounding.  (The time-transform matrices
    ``As``/``frequencies`` are handled separately by ``get_freq_to_time_matricies``
    and already computed once per unique sounding, so they are untouched here.)

    Because the receiver sits a fixed offset above the source (``z = h + rx_z``),
    the exponent is ``-lambd*(2*h + rx_z)``, so the entire height dependence is the
    scalar ``exp(-2*lambd*h)``.  The coefficients at any height are therefore an
    EXACT rescale of the coefficients at a single reference height ``h0``::

        C0s(h) = C0s(h0) * exp(-2*lambd*(h - h0))
        C1s(h) = C1s(h0) * exp(-2*lambd*(h - h0))

    So instead of rebuilding all N coefficient sets (the dominant fixed cost of a
    large inversion) this builds ONE coefficient set at a reference height and
    applies a per-sounding scalar ``exp``.  This is exact to floating-point epsilon
    (not an approximation): the forward response and the inverted model are
    identical to the stock per-sounding build.  ``h0`` is anchored at the survey
    minimum height so every rescale exponent is ``<= 0`` (no overflow; it underflows
    to 0 at the highest wavenumbers exactly as the stock build does at that height).
    The per-sounding source height is v022's ``h_vector`` (source z above
    topography); the reference height is set by overriding the height entry of the
    single-sounding coefficient args, so no source objects or topography are
    mutated.
    """

    def get_hankel_coefficients(self):
        import time as _time
        from simpeg.electromagnetics.time_domain.simulation_1d_stitched import (
            run_simulation_time_domain,
        )
        if getattr(self, "_hankel_coefficients", None) is not None:
            return self._hankel_coefficients
        if self.topo is None:
            self.set_null_topography()
        n = self.n_sounding
        heights = np.asarray(self.h_vector, dtype=float).reshape(-1)

        # Build the coefficient kernel ONCE, at the minimum survey height h0.
        # Anchoring at the minimum keeps every rescale exponent -2*lambd*(h-h0) <= 0,
        # so exp() never overflows (it underflows to 0 at the highest wavenumbers,
        # exactly as the stock per-sounding build does at that height).
        # sounding 0's args are the template; only the source height (index 11,
        # the h_vector entry passed to run_simulation) is overridden to h0.  The
        # hankel coefficients are model-independent (sigma/thicknesses do not enter
        # C0s/C1s), so reusing sounding 0's model rows is exact.
        h0 = float(heights.min())
        base_args = list(self.input_args_for_coefficients(0, output_type="hankel"))
        base_args[11] = h0   # source height above topo (h_vector entry)

        _t0 = _time.time()
        lambs, u_lambs, inv_lambs, C0_ref, C1_ref, W = \
            run_simulation_time_domain(tuple(base_args))
        print(f"##FASTCOEFF## built 1 reference coefficient set at h0={h0:.1f} m in "
              f"{_time.time()-_t0:.2f}s, exact-rescaled to {n} soundings "
              f"(height {heights.min():.1f}..{heights.max():.1f} m)")

        # Exact factorization: C0s(h) = C0s(h0) * exp(-2*lambd*(h-h0)).  lambs has the
        # same shape as C0_ref/C1_ref, so the scalar height delta broadcasts directly.
        coeffs = []
        for i in range(n):
            s = np.exp(-2.0 * lambs * (heights[i] - h0))
            coeffs.append((lambs, u_lambs, inv_lambs, C0_ref * s, C1_ref * s, W))
        self._hankel_coefficients = coeffs
        return self._hankel_coefficients


class XYZSystem(object):
    """This is a base class for system descriptions for moving EM
    acquisition platforms such as AEM (aerial EM), TTEM (towed time
    domain EM). The base assumption and simplification provided by
    this class is that the setup of receiver(s) and transmitter(s) is
    independent of the data, save for their absolute positions (but
    relative positions are still independent from data).

    Each subclass of this class, describes a particular setup of
    transmitters, receivers including dipole moments, waveforms,
    positions etc, as well as inversion parameters.

    A subclass can then be instantiated together with an XYZ file
    structure with raw data read using libaarhusxyz.XYZ(), to form an
    invertible object, or with a model read using the same library to
    do forward modelling.

    Basic usage:

    ```
    class MySystem(XYZSystem):
        def make_system(self, idx, location, times):
            # Your code here

    inv = MySystem(libaarhusxyz.XYZ("measured.xyz"))
    sparse, l2 = inv.invert()
    sparse.dump("sparse.xyz")
    l2.dump("l2.xyz")
    ```

    Not that any class level attribute, such as `startmodel__n_layer`, can be
    overridden by a parameter when instantiating the class, e.g. 

    ```
    MySystem(libaarhusxyz.XYZ("measured.xyz"), startmodel__n_layer=10)
    ```
    """
    
    
    def __init__(self, xyz, **kw):
        self._xyz = xyz
        self.options = kw
        if self.validate:
            self.do_validate()

    validate = True
    "Validate input data scaling etc. prior to inversion"
    def do_validate(self):
        if "dbdt_ch1gt" in self._xyz.layer_data:
            dbdt = -self._xyz.layer_data["dbdt_ch1gt"].values.flatten() * self._xyz.model_info.get("scalefactor", 1)
            assert np.nanmean(dbdt) < 1e-3, "Unit for dbdt is probably wrong. Please set scalefactor."
        
    def __getattribute__(self, name):
        options = object.__getattribute__(self, "options")
        if name in options: return options[name]
        return object.__getattribute__(self, name)

    @classmethod
    def load_gex(cls, gex):
        """Accepts a GEX file loaded using libaarhusxyz.GEX() and returns a
        new subclass of this system with the GEX attached, ready to be used
        for inversion and forward modelling. Systems that describe the
        instrument entirely in code (e.g. SyntheticTEMXYZSystem) do not use
        the GEX, but accept and ignore it here so the calling convention is
        the same for every system."""
        class GexSystem(cls):
            pass
        GexSystem.gex = gex
        return GexSystem


    sounding_filter = slice(None, None, None)

    @property
    def gate_filter(self):
        filt = {}
        for key in self._xyz.layer_data.keys():
            # Identify the channel from the ``ch<N>`` token, not the first run of
            # digits in the key. An array named for a component the instrument
            # description omits has digits that are not a channel number; handing
            # it another channel's mask applies a wrong-width boolean and raises,
            # so the dataset could not be processed at all. A key carrying no
            # ``ch`` token (resistivity, dep_top, ...) matches nothing and is
            # carried through unfiltered.
            match = re.search(r"ch(\d+)", key, re.IGNORECASE)
            if match is None:
                continue
            channel = int(match.group(1)) - 1
            if not (0 <= channel < len(self.times_filter)):
                continue
            mask = self.times_filter[channel]
            n_gates = self._xyz.layer_data[key].shape[1]
            if len(mask) < n_gates:
                # The system declares no (or too few) gate times for this
                # channel: carry the array through unfiltered rather than apply
                # a wrong-width mask.
                continue
            filt[key] = mask[:n_gates]
        return filt
        
    @property
    def xyz(self):
        return xyzfilter.FilteredXYZ(self._xyz, self.sounding_filter, self.gate_filter)
    
    def make_system(self, idx, location, times):
        """This method should return a list of instances of some
        simpeg.survey.BaseSrc subclass, such as
        simpeg.electromagnetics.time_domain.sources.MagDipole.

        idx is an index into self.xyz.flightlines
        location is a tuple (x, y, z) corresponding to the coordinates
            found at that index in self.xyz.flightlines
        times is whatever is returned by self.times, typically a list
            of gate times, or for a multi channel system, a tuple of
            such lists, one for each channel.
        """
        raise NotImplementedError("You must subclass XYZInversion and override make_system() with your own method!")

    @property
    def times_full(self):
        # Read the full (unfiltered) gate times from the raw data (self._xyz),
        # not the filtered view (self.xyz). self.xyz builds a FilteredXYZ whose
        # gate_filter derives from times_filter -> times_full; going through
        # self.xyz here would recurse (gate_filter -> times_filter -> times_full
        # -> xyz -> gate_filter). The "full" times are by definition the raw,
        # pre-filter ones anyway.
        return [np.array(self._xyz.model_info['gate times for channel 1'])]

    @property
    def times_filter(self):
        return [np.ones(len(times), dtype=bool) for times in self.times_full]
    
    @property
    def times(self):
        return [times_full if times_filter is None else times_full[times_filter]
                for times_full, times_filter
                in zip(self.times_full, self.times_filter)]
    
    startmodel__n_layer = 30
    "Number of 1D model layers per sounding. More layers give finer depth resolution but increase computation time. Typical range: 20–35. Depth extent is controlled by 'top_depth_last_layer'."
    @property
    def n_layer_used(self):
        if "resistivity" in self.xyz.layer_data:
            return self.xyz.resistivity.shape[1]
        return self.startmodel__n_layer
    
    @property
    def data_array_nan(self):
        return self.xyz.dbdt_ch1gt.values.flatten()

    @property
    def data_array(self):
        dobs = self.data_array_nan
        return np.where(np.isnan(dobs), 9999., dobs)
    
    @property
    def data_uncert_array(self):
        return self.xyz.dbdt_std_ch1gt.values.flatten()

    @property
    def data_uncert_array_culled(self):
        dobs = self.data_array_nan
        return np.where(np.isnan(dobs) | np.isnan(self.data_uncert_array), np.inf, self.data_uncert_array)

    dipole_moments = [1]
    
    uncertainties__std_data: float = 0.01
    "Minimum relative error as a fraction of data amplitude, applied as max(this, the file's dbdt_std). Default 0.01 (1%), small on purpose: the errors in the file are the ones a processing pipeline assigned and they weight the data in the inversion, so this floor should rarely raise them -- a delivery whose stacking gives 2% keeps its 2%. Raise it only for data that carry no uncertainties of their own (e.g. a forward model); 0.03 restores the earlier default. A float, so forms accept fractional values."
    uncertainties__std_data_override = False
    "If true, ignore per-sounding noise from stacking and apply 'std_data' uniformly to all soundings. Use when data lacks measured STD (e.g. forward model output), or to impose a uniform noise floor across the survey."
    uncertainties__noise_level_1ms = 1e-9
    "Absolute noise floor amplitude at 1 ms gate time (V/Am²). Sets a practical lower bound on uncertainty for early-time gates. Scales with gate time as noise_level_1ms × (t × 1000)^noise_exponent. Typical range: 1e-13 (quiet system) to 1e-9 (noisy). Check system specs or late-time noise in your data."
    uncertainties__noise_exponent = -0.5
    "Power-law time exponent for the noise floor decay. Default -0.5 means noise scales as t^(-0.5), a common approximation for AEM systems. Combined with 'noise_level_1ms' to form the time-varying noise floor: N(t) = noise_level_1ms × (t × 1000)^noise_exponent."
    @property
    def uncert_array(self):
        n_sounding = len(self.xyz.flightlines)
        
        # 1e3 to compensate for noise level being at 1 millisecond
        noise = np.hstack([np.tile((times*1e3)**self.uncertainties__noise_exponent
                                   * (self.uncertainties__noise_level_1ms / moment),
                                   (n_sounding, 1))
                           for times, moment in zip(self.times, self.dipole_moments)]).flatten()

        if not self.uncertainties__std_data_override:
            stds = np.where(self.data_uncert_array_culled < self.uncertainties__std_data,
                            self.uncertainties__std_data,
                            self.data_uncert_array_culled)
            uncertainties = stds * np.abs(self.data_array_nan) + noise
        else:
            uncertainties = self.uncertainties__std_data*np.abs(self.data_array_nan) + noise
        
        return np.where(np.isnan(self.data_array_nan), np.inf, uncertainties)

    startmodel__thicknesses_type: typing.Literal['logspaced', 'geometric', 'time'] = "logspaced"
    "Layer thickness scheme. 'logspaced': layers increase in thickness logarithmically from top to bottom — recommended for most AEM surveys. 'geometric': each layer is a fixed ratio thicker than the one above (set ratio with 'thicknesses_geometric_factor'). 'time': layer boundaries are scaled to gate times (good for data-adaptive depth discretization)."
    startmodel__thicknesses_minimum_dz = 1
    "Thickness of the shallowest layer (m). Controls near-surface resolution. Used by 'logspaced' and 'geometric' thickness schemes. Typical: 1–5 m for shallow targets, 5–10 m for deep regional surveys."
    startmodel__top_depth_last_layer = 400
    "Depth to the top of the deepest layer (m), used by the 'logspaced' scheme. Should match the approximate depth of investigation (DOI) for the survey. Typical AEM DOI: 100–500 m depending on system moment and ground conductivity. Setting this too deep wastes model parameters on unresolved depths."
    startmodel__thicknesses_geomtric_factor = 1.15309
    "Layer thickness ratio for the 'geometric' scheme — each layer is this factor thicker than the one above. Default 1.153 gives approximately log-spaced layers. Increase for faster depth growth; decrease for more uniform thickness."

    def make_thicknesses(self):
        # If we already have thicknesses because input is a model, don't deviate from that
        if "dep_top" in self.xyz.layer_params:
            return np.diff(self.xyz.layer_params["dep_top"].values)
        if self.startmodel__thicknesses_type == "logspaced":
            thk = build_log_spaced_layer_thick(first_thk=self.startmodel__thicknesses_minimum_dz,
                                               last_dep_top=self.startmodel__top_depth_last_layer,
                                               numlay=self.n_layer_used)
            # print(thk)
            return thk
        elif self.startmodel__thicknesses_type == "geometric":
            return simpeg.electromagnetics.utils.em1d_utils.get_vertical_discretization(self.n_layer_used - 1,
                                                                                        self.startmodel__thicknesses_minimum_dz,
                                                                                        self.startmodel__thicknesses_geomtric_factor)
        elif self.startmodel__thicknesses_type == "time":
            # FIX ME: if model is given it should use the resistivities in the model, not self.startmodel__res
            return simpeg.electromagnetics.utils.em1d_utils.get_vertical_discretization_time(
                np.sort(np.concatenate(self.times)),
                sigma_background=1./self.startmodel__res,
                n_layer=self.n_layer_used-1
            )
        else:
            raise Exception("unknown thickness type")

    def make_survey(self):
        times = self.times
        xyz = self.xyz
        systems = [
            self.make_system(
                idx,
                xyz.flightlines.loc[
                    idx, [xyz.x_column, xyz.y_column, xyz.alt_column]
                ].astype(float).values,
                times)
            for idx in range(0, len(xyz.flightlines))]
        return tdem.Survey([
            source
            for sources in systems
            for source in sources])

    def n_param(self, thicknesses):
        return (len(thicknesses)+1)*len(self.xyz.flightlines)
    
    simulation__solver : typing.Literal['LU', 'pardiso'] = 'LU'
    "Linear solver backend for the forward simulation. 'LU' uses scipy sparse LU decomposition (default, no extra dependencies). 'pardiso' uses Intel MKL Pardiso via pymatsolver — significantly faster for large problems but requires compatible hardware and the pymatsolver package."
    simulation__parallel = True
    "Run forward simulations for each sounding in parallel. Strongly recommended for production runs. Set to False only for single-threaded debugging in a notebook."
    simulation__n_cpu = 0
    "Number of CPU threads for parallel simulation. Default 0 means auto-detect from the pod's CPU limit (CPU_LIMIT env var, then cgroup CFS quota, then node core count); None is treated the same way. A positive value pins that many worker processes verbatim (explicit override always wins). Increasing beyond the number of physical cores gives diminishing returns."
    simulation__fast_coefficients = False
    "Build the per-sounding forward coefficients by an EXACT single-reference rescale over source height (see Simulation1DLayeredStitchedFastCoeff). Replaces the O(n_soundings) coefficient build (the dominant fixed cost of a large inversion) with one reference build plus a per-sounding scalar exp. Exact to floating-point epsilon under fixed survey geometry: the forward response and inverted model are identical to the stock per-sounding build. Belongs to the simpeg forward; the anemone forward does the same rescale itself and ignores this."
    simulation__forward : typing.Literal['simpeg', 'anemone'] = _SIMULATION_DEFAULTS["forward"]
    "Which code computes the forward response and its Jacobian. 'simpeg' is simpeg's own stitched 1D forward, one sounding per worker process. 'anemone' is anemone's PyTorch forward, which evaluates batches of soundings in one call on a CPU or a GPU, models the transmitter as the GEX's polygon loop and averages each gate over its window; it needs torch and anemone installed (the simpeg[anemone] extra) and a system described by a GEX. The default is the environment's (YMERFLOW_SIMULATION_FORWARD), 'simpeg' where that is not set. The run's log says which forward was built."
    simulation__device : typing.Literal['cpu', 'cuda', 'mps'] = _SIMULATION_DEFAULTS["device"]
    "Where the anemone forward runs: 'cpu', 'cuda' (an NVIDIA GPU) or 'mps' (the GPU of Apple silicon, float32 only). The simpeg forward does not use it. Default from YMERFLOW_SIMULATION_DEVICE, 'cpu' where that is not set."
    simulation__dtype : typing.Literal['float64', 'float32', 'mixed'] = _SIMULATION_DEFAULTS["dtype"]
    "Precision of the anemone forward's arithmetic. 'float64' is double precision throughout. 'float32' sets the forward up in double precision and evaluates it in single precision, which is what most GPUs run fast. 'mixed' keeps the layered-earth reflection coefficient and its derivative in double precision and does the transforms to gate values in single precision. The response and the Jacobian come back to simpeg in double precision in every case. The simpeg forward does not use it. Default from YMERFLOW_SIMULATION_DTYPE, 'float64' where that is not set."
    simulation__batch_size : int = _SIMULATION_DEFAULTS["batch_size"]
    "Soundings the anemone forward evaluates per call. Memory sets the limit, more than speed: the Jacobian's working arrays grow with layers x soundings per call x kernel points. 0 uses the backend's default. The simpeg forward does not use it. Default from YMERFLOW_SIMULATION_BATCH_SIZE, 0 where that is not set."

    def _simulation_n_cpu(self):
        """``simulation__n_cpu``, with 0 or None resolved to the CPUs this process may use."""
        n_cpu = self.simulation__n_cpu
        if n_cpu is None or n_cpu == 0:
            n_cpu = detect_cpu_availability()
        return n_cpu

    def _simulation_solver(self):
        """The linear solver class ``simulation__solver`` names.

        The stitched 1D forwards solve no linear system themselves. The inversion
        takes the simulation's solver for the regularization's Hessian, so every
        forward's simulation is given the same one.

        Raises
        ------
        ValueError
            If Pardiso is asked for where pymatsolver cannot provide it.
        """
        if 'pardiso' in self.simulation__solver.lower():
            if not PARDISO_AVAILABLE:
                raise ValueError(
                    "simulation__solver is 'pardiso', but pymatsolver's Pardiso is not available "
                    "in this environment (it needs the pydiso package, on x86-64 with Intel MKL). "
                    "Use 'LU', or install pydiso.")
            print('Using Pardiso solver')
            return PardisoSolver
        print('Using default (spLU) solver')
        return SolverLU

    def make_anemone_simulation(self, survey, thicknesses):
        """The simulation with anemone's forward; for systems described by a GEX.

        The anemone forward needs the transmitter loop, the receiver position,
        the gate windows, the waveforms and the receiver filters, which a
        system knows only from a GEX. ``MeasuredTEMXYZSystem`` provides this.

        Raises
        ------
        NotImplementedError
            Always, in this base class.
        """
        raise NotImplementedError(
            "simulation__forward is 'anemone', but %s does not describe its "
            "instrument by a GEX, which the anemone forward is built from. Use "
            "the Measured TEM system, or simulation__forward='simpeg'."
            % type(self).__name__)

    def make_simulation(self, survey, thicknesses):
        forward = self.simulation__forward
        if forward == "anemone":
            return self.make_anemone_simulation(survey, thicknesses)
        if forward != "simpeg":
            raise ValueError(
                "simulation__forward is %r; it must be one of %s."
                % (forward, ", ".join(SIMULATION_FORWARDS)))
        n_cpu = self._simulation_n_cpu()
        sim_cls = (Simulation1DLayeredStitchedFastCoeff
                   if self.simulation__fast_coefficients
                   else tdem.Simulation1DLayeredStitched)
        return sim_cls(
            survey=survey,
            thicknesses=thicknesses,
            sigmaMap=maps.ExpMap(nP=self.n_param(thicknesses)),
            solver=self._simulation_solver(),
            parallel=self.simulation__parallel,
            n_cpu=n_cpu)

    def make_data(self, survey):
        return data.Data(
            survey,
            dobs=self.data_array,
            standard_deviation=self.uncert_array)
    
    def make_misfit_weights(self):
        return 1./self.uncert_array

    def make_misfit(self, thicknesses):
        survey = self.make_survey()

        dmis = data_misfit.L2DataMisfit(
            simulation=self.make_simulation(survey, thicknesses),
            data=self.make_data(survey))
        dmis.W = self.make_misfit_weights()
        return dmis
    
    startmodel__res=100.
    "Uniform starting resistivity (Ω·m). All soundings begin from a homogeneous halfspace at this value. Should be a reasonable estimate of the background resistivity — a poor choice increases iteration count. Typical values: 10 Ω·m (conductive settings, e.g. saline groundwater), 100 Ω·m (moderate), 1000 Ω·m (resistive, e.g. crystalline rock or dry alluvium)."

    clustering__enabled = False
    "Set to True to cluster soundings before inversion. K is selected automatically via the Kneedle algorithm (requires the kneed package)."
    clustering__k_range = range(2, 20)
    "K values scanned when selecting the number of clusters automatically."
    clustering__random_seed: int = None
    "Random seed for K-means reproducibility. Set to a fixed integer for reproducible results across runs. Leave blank (None) for random initialization."
    clustering__valid_gate_threshold = 0.5
    "Gates present in fewer than this fraction of soundings are excluded from the feature vector."

    startmodel__dataset: typing.Annotated[list, {"json_schema": {"items": {
        "type": "string", "format": "uri", "x-format": "dataset"}}}] = None
    "Earlier inversion models to start from, for example one laterally constrained inversion per line (a path or an XYZ object, or a list of them). Each sounding takes the model sounding with the same line and sounding_id when the data and every model carry both, otherwise the nearest model sounding within startmodel__fill_distance, otherwise the usual start: the clustered start if clustering__enabled, else the halfspace at startmodel__res. There is no interpolation between model soundings. The starting beta then follows the models' recorded final_beta (directives__beta__warm_factor), and regularization__mref 'auto' becomes the halfspace. Leave empty for a cold start."
    startmodel__fill_distance: float = None
    "Largest distance (CRS linear unit) from a sounding to a start-model sounding for a match by position. Leave blank for 1.5 times the median line spacing, so a line with no model of its own is filled from its neighbors."
    startmodel__resample_layers: bool = True
    "When the start models' layers differ from this inversion's: True (default) resamples their log10 resistivity onto this inversion's layers and names both layerings in the log; False stops the run with an error."
    startmodel__lateral_median: float = 0.
    "Radius (CRS linear unit) of a median filter applied to the start model before the run, layer by layer, to take line-to-line differences out of it. 0 (default) is off."

    def _make_clusterer(self):
        return XYZClusterer(
            xyz=self.xyz,
            k_range=self.clustering__k_range,
            random_seed=self.clustering__random_seed,
            valid_gate_threshold=self.clustering__valid_gate_threshold,
        )

    def make_startmodel(self, thicknesses):
        """Return the start model, log conductivity [ln(S/m)], one block of layers per sounding.

        From ``startmodel__dataset`` when it is set, else the clustered start when
        ``clustering__enabled``, else the halfspace at ``startmodel__res``; then the
        optional ``startmodel__lateral_median``.
        """
        # An empty list, as a form sends for an untouched field, is a cold start.
        if self.startmodel__dataset:
            startmodel = self._dataset_startmodel(thicknesses)
        elif self.clustering__enabled:
            startmodel = self._clustered_startmodel(thicknesses)
        else:
            startmodel = self._halfspace_startmodel(thicknesses)
        if self.startmodel__lateral_median:
            xyz = self.xyz
            xy = xyz.flightlines[[xyz.x_column, xyz.y_column]].values.astype(float)
            startmodel = lateral_median(startmodel.reshape(len(xy), -1), xy,
                                        self.startmodel__lateral_median).ravel()
        return startmodel

    def _halfspace_startmodel(self, thicknesses):
        """The halfspace at startmodel__res, as log conductivity [ln(S/m)]."""
        return np.log(np.ones(self.n_param(thicknesses)) * 1/self.startmodel__res)

    def _start_models(self):
        """The models in startmodel__dataset, loaded once."""
        if not hasattr(self, '_loaded_start_models'):
            self._loaded_start_models = load_start_models(self.startmodel__dataset)
        return self._loaded_start_models

    def _dataset_startmodel(self, thicknesses):
        """The start model taken sounding by sounding from startmodel__dataset [ln(S/m)].

        Also sets ``startmodel_report``: how many soundings took each path, the fill
        distance, and the layerings, which make_inversion_outputs writes into the
        outputs' ``model_info``.
        """
        # Cached like the clustered start: make_mref and inv.run both ask for it.
        if hasattr(self, '_cached_dataset_startmodel'):
            return self._cached_dataset_startmodel

        xyz = self.xyz
        xy = xyz.flightlines[[xyz.x_column, xyz.y_column]].values.astype(float)
        n_layers = len(thicknesses) + 1

        res, xy_model, keys_model, resampled = [], [], [], []
        for model in self._start_models():
            model_res, layerings = start_model_resistivity(
                model, thicknesses, resample=self.startmodel__resample_layers)
            usable = np.isfinite(model_res).all(axis=1)
            fl = model.flightlines[usable]
            res.append(model_res[usable])
            xy_model.append(fl[[model.x_column, model.y_column]].values.astype(float))
            keys_model.append(sounding_keys(fl, model.line_id_column))
            resampled += layerings
        res, xy_model = np.vstack(res), np.vstack(xy_model)

        keys = sounding_keys(xyz.flightlines, xyz.line_id_column)
        if keys is None or any(k is None for k in keys_model):
            keys = keys_model = None
        else:
            keys, keys_model = pd.MultiIndex.from_frame(keys), pd.MultiIndex.from_frame(pd.concat(keys_model))

        fill = self.startmodel__fill_distance
        if fill is None:
            line = xyz.flightlines[xyz.line_id_column].values if xyz.line_id_column else np.zeros(len(xy))
            spacing = median_line_spacing(xy, line)
            if not np.isfinite(spacing):   # one line: fill gaps along it instead
                spacing = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
            fill = 1.5 * spacing

        index, by_id = match_soundings(xy, xy_model, fill, keys, keys_model)
        matched = index >= 0
        startmodel = np.empty((len(xy), n_layers))
        startmodel[matched] = np.log(1 / res[index[matched]])
        fallback = "clustered start" if self.clustering__enabled else "halfspace"
        if not matched.all():
            rest = (self._clustered_startmodel(thicknesses) if self.clustering__enabled
                    else self._halfspace_startmodel(thicknesses))
            startmodel[~matched] = rest.reshape(len(xy), n_layers)[~matched]

        target = describe_layers(layer_tops(thicknesses))
        layers = ("resampled onto %s from %s" % (target, "; ".join(dict.fromkeys(resampled)))
                  if resampled else "the inversion's own, %s" % target)
        self.startmodel_report = {
            "startmodel_by_id": int(by_id.sum()),
            "startmodel_by_position": int((matched & ~by_id).sum()),
            "startmodel_by_fallback": int((~matched).sum()),
            "startmodel_fallback": fallback,
            "startmodel_fill_distance": float(fill),
            "startmodel_layers": layers,
        }
        print("Warm start: %d soundings matched by id, %d by position (fill distance %.4g), "
              "%d from the %s; layers: %s"
              % (by_id.sum(), (matched & ~by_id).sum(), fill, (~matched).sum(), fallback, layers))

        self._cached_dataset_startmodel = startmodel.ravel()
        return self._cached_dataset_startmodel

    def _clustered_startmodel(self, thicknesses):
        """The clustered start model [ln(S/m)]: each sounding takes its cluster medoid's inverted model."""
        # Cached: make_regularization → make_mref → make_startmodel triggers the cluster
        # inversion; inv.run(make_startmodel(...)) then returns the same array cheaply.
        if hasattr(self, '_cached_cluster_startmodel'):
            return self._cached_cluster_startmodel

        clusterer = self._make_clusterer()
        self._clusterer = clusterer
        print(f"Clustering: fitting {len(self.xyz.flightlines)} soundings")
        self._cluster_ids = clusterer.fit()

        # Medoid indices are into self.xyz (filtered, 0-based).  Map them to
        # raw _xyz indices so the child can filter exactly once, the same way
        # the parent does, avoiding any double-filter width mismatch.
        medoid_filtered = clusterer.medoid_indices_
        sf = self.sounding_filter
        if isinstance(sf, slice):
            raw_medoid_indices = medoid_filtered
        elif hasattr(sf, 'dtype') and sf.dtype == bool:
            raw_medoid_indices = np.where(sf)[0][medoid_filtered]
        else:
            raw_medoid_indices = np.asarray(sf)[medoid_filtered]

        print(f"Clustering: inverting {clusterer.n_clusters_} medoid soundings")

        # Inherit the parent's options (n_layer, n_cpu, gate_filter__*, etc.),
        # excluding clustering namespaces.  The child uses self._xyz directly with
        # sounding_filter selecting only the K medoid rows; its gate filter is
        # applied once, identically to the parent — no special time overrides needed.
        cluster_opts = {
            key: val for key, val in self.options.items()
            if not (key.startswith('clustering__') or key.startswith('cluster_inversion__'))
        }
        cluster_opts['clustering__enabled'] = False  # prevent recursion
        cluster_opts['startmodel__dataset'] = None   # the medoids start cold
        cluster_opts['startmodel__lateral_median'] = 0
        cluster_opts['validate'] = False
        cluster_opts['doi__enable'] = False  # only the start model is used
        # No lateral links between medoids: every lateral alpha 0, and the lengths the parent
        # was given dropped, since they would disagree with it. (An option set to None
        # means "not given", so the default lengths would come back.)
        for key in ('alpha_r', 'alpha_r_inline', 'alpha_r_otherline'):
            cluster_opts['regularization__' + key] = 0
        for key in ('L_r', 'L_inline', 'L_otherline'):
            cluster_opts['regularization__' + key] = None
        cluster_opts['sounding_filter'] = raw_medoid_indices
        for key, val in self.options.items():
            if key.startswith('cluster_inversion__'):
                cluster_opts[key[len('cluster_inversion__'):]] = val

        cluster_system = type(self)(self._xyz, **cluster_opts)
        self._cluster_system = cluster_system  # expose for diagnostics (iteration count)
        _, cluster_l2 = cluster_system.invert()

        startmodel = clusterer.cluster_models_to_startmodel(
            cluster_l2, thicknesses, len(self.xyz.flightlines), self.startmodel__res,
            raw_medoid_indices=raw_medoid_indices)
        self._cached_cluster_startmodel = startmodel
        return startmodel

    regularization: LENGTH_SCALE_GROUP
    "Smallness and smoothness weights. Each smoothness weight alpha has a length scale L, alpha = alpha_s * L**2, and either can be given."
    regularization__mref: typing.Literal['auto', 'startmodel', 'halfspace'] = 'auto'
    "Reference model for regularization: 'startmodel' uses the start model (the cluster-derived one when clustering is on); 'halfspace' uses a flat halfspace at startmodel__res. 'auto' (default) is 'halfspace' when starting from startmodel__dataset, so the smallness term does not pull the result back toward the earlier models, and 'startmodel' otherwise."

    def make_mref(self, thicknesses):
        """Return the reference model for regularization."""
        mref = self.regularization__mref
        if mref == 'auto':
            mref = 'halfspace' if self.startmodel__dataset else 'startmodel'
        if mref == 'halfspace':
            return self._halfspace_startmodel(thicknesses)
        return self.make_startmodel(thicknesses)

    # FIXME!!! Should alpha_s's default be set to something based off the model domain?
    #  https://giftoolscookbook.readthedocs.io/en/latest/content/fundamentals/Alphas.html
    #  Here it talks about how how alpha_s is often set to
    #  alpha_s = 1/(h**2),
    #  where h is the cell size dimension for the core region.
    #  for us h could be
    #    1) the height of the last, non-halfspace layer,
    #    2) the average thickness of our model domain,
    #    3) the average sounding spacing.
    #    4) 1e-4 as proposed in the link above
    #    5) line spacing (if 100m then alpha_s = 1e-4, if 400m then 6.3e-6)
    #    6) geomean of the linespacing and sounding spacing: sqrt(line_space * sound_space)
    #        - 25m sounding spacing, 100m line spacing: h=50, alpha_s=4e-4
    regularization__alpha_s = 1e-4
    """Smallness weight: pulls every model cell toward the reference model (regularization__mref).

    Unlike the smoothness terms, which act between neighboring cells, alpha_s acts on each cell
    alone: it adds a cost for any cell that deviates from the reference model, regardless of its
    neighbors. This is important in poorly-sampled regions (deep layers, survey edges) where the
    data have little sensitivity; without alpha_s the model is free to drift to arbitrary values
    in those regions.

    The smoothness weights are tied to it by their length scales, alpha = alpha_s * L**2 (see
    regularization__L_r). A length scale is the distance at which smoothness and smallness weigh
    the same: structure shorter than L is smoothed out, and further than L from where the data
    constrain the model, the reference model takes over. Changing only alpha_s keeps the lengths
    and scales every alpha with it, so the shape of the regularization is unchanged and only its
    overall size moves, which an estimated starting beta follows.

    alpha_s does NOT control lateral resolution; the length scales do. At the default 1e-4 the
    default lengths give alpha_r 25 and alpha_z 0.25.
    """
    regularization__alpha_r = 25.
    """Lateral smoothness weight for data that cannot be split along and between lines.

    The lateral links are normally split along and between flight lines, each kind with its own
    weight (alpha_r_inline, alpha_r_otherline). That needs a line column and the flight order
    within each line, an along-line distance (xdist) or a time (timestamp) column; data
    normalized by libaarhusxyz always have both. Data without either fall back to linking the
    soundings by a Delaunay triangulation of their positions, every link weighted by alpha_r, and
    the run log and the outputs' model_info (lateral_links) say so.

    Each link's difference is divided by the link's length (ymerflow-business#119), so lateral
    smoothness is a gradient and alpha_r is easier to read as its length scale,
    L_r = sqrt(alpha_r / alpha_s): the default 25 with alpha_s 1e-4 is L_r 500 m. alpha_r has no
    effect on vertical structure within a sounding; use alpha_z for that.
    """
    regularization__L_r: float = 500.
    """Length scale of alpha_r, in the CRS linear unit (m or ft): alpha_r = alpha_s * L_r**2.

    Another way to give alpha_r. An alpha's default and its length's default agree at the default
    alpha_s, and a default never counts as given: set one of the pair and the other follows from
    it; set both and they must agree to one part in a million, or the run stops naming both. Set
    neither and the default length holds, so changing only alpha_s keeps the length and moves the
    alpha. The same holds for L_z, L_inline and L_otherline. The default lengths are meters; with
    a CRS in feet, give them. The run log prints every alpha with its length."""
    regularization__alpha_z = 0.25
    """Vertical smoothness weight: penalizes resistivity gradients between adjacent layers within each sounding.

    Each difference is divided by the distance between the layer centers, so vertical smoothness
    is a gradient and alpha_z sets a vertical length scale, L_z = sqrt(alpha_z / alpha_s): the
    default 0.25 with alpha_s 1e-4 is L_z 50 m. A longer L_z gives models that change more slowly
    with depth; a shorter one allows sharper boundaries at depth.

    The ratio of the lateral to the vertical length sets the anisotropy of the regularization:
    by default the model is smoothed over 500 m laterally and 50 m vertically.
    """
    regularization__L_z: float = 50.
    "Length scale of alpha_z, in the CRS linear unit: alpha_z = alpha_s * L_z**2. Give either one; see L_r."
    regularization__distance_weighted: typing.Annotated[bool, {"swaggerspect_deprecated": True}] = None
    """Deprecated and ignored: distance weighting is always on (ymerflow-business#119). Leave it unset.

    Accepted only so that saved parameter sets that carry it still run: true is ignored with a
    warning, false stops the run. To be removed; see docs/plans/drop-distance-weighted.md."""
    regularization__alpha_r_inline: float = 25.
    """Lateral weight of the links along each flight line (YmerFlow/simpeg#31).

    The lateral smoothness has two kinds of link, each with its own weight. Inline links join
    consecutive soundings of the same line in flight order (by along-line distance, xdist, or by
    time where there is none). Otherline links are the Delaunay edges between soundings on
    different lines; Delaunay edges between two soundings of the same line are left out, since
    the inline chain replaces them. A tie line is simply another line, so a crossing is a short
    otherline link. Both default to 25 (L 500 m at alpha_s 1e-4), so by default every link has
    the same length scale. Needs a line column and an xdist or timestamp column; without either,
    the links fall back to the triangulation with alpha_r (see alpha_r). Both 0 leaves no lateral
    smoothness."""
    regularization__L_inline: float = 500.
    "Length scale of alpha_r_inline, in the CRS linear unit: alpha_r_inline = alpha_s * L_inline**2. Give either one; see L_r."
    regularization__alpha_r_otherline: float = 25.
    """Lateral weight of the links between flight lines; see alpha_r_inline.

    The pull a sounding feels from parallel lines a distance l away is about
    4 * (L_otherline / l)**2 relative to the smallness, so holding lines 2 km apart together
    takes L_otherline of the order of a kilometer: at 100 m the lines are effectively
    independent, and at the default 500 m lines 2 km apart pull on each other at about a
    quarter of the smallness. 0 inverts each line on its own, all lines sharing one beta
    schedule and one stopping rule."""
    regularization__L_otherline: float = 500.
    "Length scale of alpha_r_otherline, in the CRS linear unit: alpha_r_otherline = alpha_s * L_otherline**2. Give either one; see L_r."

    def _given(self, name):
        """True if parameter ``name`` was set, as an option or on a subclass, rather than left at XYZSystem's default."""
        if name in self.options:
            return True
        mro = type(self).__mro__
        return any(name in vars(cls) for cls in mro[:mro.index(XYZSystem)])

    def smoothness_weights(self):
        """The smoothness alphas with their length scales, each alpha / length pair resolved.

        Returns
        -------
        dict
            ``alpha_s``; ``alpha_r``, ``L_r``; ``alpha_z``, ``L_z``; ``alpha_r_inline``,
            ``L_inline``, ``alpha_r_otherline``, ``L_otherline``; ``split`` (bool), whether
            the data have the line and flight-order columns the split along and between lines
            needs (otherwise the lateral links are the triangulation's, with ``alpha_r``).
            Lengths are in the CRS linear unit, None where alpha_s is 0 (a length has no
            meaning then).

        Raises
        ------
        ValueError
            If an alpha and its length were both given and disagree, or the deprecated
            regularization__distance_weighted is false.
        """
        if self.regularization__distance_weighted is not None:
            if not self.regularization__distance_weighted:
                raise ValueError("regularization__distance_weighted = False is no longer possible: "
                                 "distance weighting is always on. Remove the field from the parameters.")
            warnings.warn("regularization__distance_weighted is deprecated and ignored, since distance "
                          "weighting is always on; remove it from the parameters. It is to be dropped, "
                          "see docs/plans/drop-distance-weighted.md.", FutureWarning)
        alpha_s = self.regularization__alpha_s
        w = {"alpha_s": alpha_s}

        def pair(alpha, length):
            a_name, l_name = "regularization__" + alpha, "regularization__" + length
            a, L = (getattr(self, n) if self._given(n) else None for n in (a_name, l_name))
            # A form may send every field, defaults included: of a pair given together, one
            # left at its default gives way to the other (the alpha, if both are).
            if a is not None and L is not None:
                if a == getattr(XYZSystem, a_name):
                    a = None
                elif L == getattr(XYZSystem, l_name):
                    L = None
            if a is None and L is None:
                # Defaults never count as given: the default length holds and the alpha
                # follows alpha_s, or with alpha_s 0 (no length) the default alpha.
                L = getattr(self, l_name) if alpha_s > 0 else None
                a = getattr(self, a_name) if L is None else None
            w[alpha], w[length] = resolve_pair(a, L, alpha_s, a_name, l_name)

        pair("alpha_r", "L_r")
        pair("alpha_z", "L_z")
        pair("alpha_r_inline", "L_inline")
        pair("alpha_r_otherline", "L_otherline")
        w["split"] = None not in self._flight_order_columns()
        return w

    def _flight_order_columns(self):
        """The line column and the flight-order column (xdist, else timestamp); None for each the data lack."""
        fl = self.xyz.flightlines
        return (self.xyz.line_id_column,
                next((c for c in ("xdist", "timestamp") if c in fl.columns), None))

    def _print_smoothness(self, w):
        """Print every smoothness alpha with its length scale, for the run log."""
        if not w["split"]:
            line_col, _ = self._flight_order_columns()
            missing = ("line" if line_col is None
                       else "along-line distance (xdist) or time (timestamp)")
            print(f"##SMOOTHNESS## The data have no {missing} column, so the lateral links are "
                  "the triangulation's, all with alpha_r, instead of split along and between lines.")
        unit = crs_unit(self.xyz.model_info.get("projection"))
        lateral = ([("alpha_r_inline", "L_inline"), ("alpha_r_otherline", "L_otherline")]
                   if w["split"] else [("alpha_r", "L_r")])
        parts = [f"alpha_s {w['alpha_s']:g}"]
        for alpha, length in lateral + [("alpha_z", "L_z")]:
            L = "" if w[length] is None else f" ({length} {w[length]:g} {unit})"
            parts.append(f"{alpha} {w[alpha]:g}{L}")
        print("##SMOOTHNESS## " + ", ".join(parts))

    def _lateral_links(self, delaunay_edges, w):
        """The inline chain and the otherline Delaunay edges, with each link's alpha.

        Parameters
        ----------
        delaunay_edges : ndarray (n_edges, 2) of int
            Edges of the triangulation of the sounding positions, as sounding indices.
        w : dict
            Resolved weights, from ``smoothness_weights``.

        Returns
        -------
        edges : ndarray (n_links, 2) of int
            Sounding index pairs; links whose alpha is 0 are left out.
        alphas : ndarray (n_links,)
        """
        fl = self.xyz.flightlines
        line_col, order_col = self._flight_order_columns()
        line = fl[line_col].to_numpy()
        inline = inline_links(line, fl[order_col].to_numpy())
        other = otherline_links(delaunay_edges, line)
        edges = np.vstack([inline, other])
        alphas = np.r_[np.full(len(inline), w["alpha_r_inline"]),
                       np.full(len(other), w["alpha_r_otherline"])]
        keep = alphas > 0
        return edges[keep], alphas[keep]

    def make_regularization(self, thicknesses):
        w = self.smoothness_weights()
        self._print_smoothness(w)
        self.smoothness_report = {"lateral_links": "inline_otherline" if w["split"] else "triangulation"}
        coords =self.xyz.flightlines[[self.xyz.x_column, self.xyz.y_column]].astype(float).values
        hz = np.r_[thicknesses, thicknesses[-1]]

        # Build the 2-D lateral mesh by triangulating the sounding positions.
        # (Near-)collinear positions — a single straight flight line, or
        # synthetic data with a constant coordinate — give a degenerate
        # triangulation (zero-area simplices) that SimplexMesh rejects. Retry
        # with a growing jitter (starting from the median sounding spacing)
        # until the triangulation is non-degenerate. Well-spread 2-D surveys
        # succeed on the first attempt with no perturbation; for a straight
        # line the jitter only sets up the lateral-constraint topology and is
        # small relative to the along-line extent.
        nn_dist, _ = cKDTree(coords).query(coords, k=2)
        spacing = np.median(nn_dist[:, 1])
        if not np.isfinite(spacing) or spacing == 0:
            spacing = 1.0
        jittered = coords
        mesh_radial = None
        for attempt in range(8):
            try:
                tri = Delaunay(jittered)
                mesh_radial = SimplexMesh(tri.points, tri.simplices)
                break
            except Exception as err:
                scale = spacing * (2 ** attempt)
                print("Lateral mesh degenerate (%s); retrying with jitter ~%.3g" % (err, scale))
                jittered = coords + np.random.randn(*coords.shape) * scale
        if mesh_radial is None:
            raise ValueError(
                "Could not build a non-degenerate lateral regularization mesh "
                "from the sounding positions")
        mesh_vertical = simpeg.electromagnetics.utils.em1d_utils.set_mesh_1d(hz)
        # Split along and between lines, each link carries its own alpha, so the lateral
        # term's alpha_r is 1. Otherwise the links are the triangulation's, as before.
        edges = alphas = None
        if w["split"]:
            edges, alphas = self._lateral_links(mesh_radial._edges, w)
        # Edge lengths come from the true sounding positions, not the jittered ones the
        # triangulation may have needed; Delaunay keeps the input point order.
        mesh_reg = simpeg.regularization.LCRegularizationMesh(
            [mesh_radial, mesh_vertical],
            locations=coords,
            edges=edges,
            edge_weights=alphas,
        )
        n_param = int(mesh_radial.n_nodes * mesh_vertical.nC)
        reg_map = simpeg.maps.IdentityMap(nP=n_param)    # Mapping between the model and regularization
        reg = simpeg.regularization.LaterallyConstrained(
            mesh_reg, mapping=reg_map,
            alpha_s = w["alpha_s"],
            alpha_r = 1.0 if w["split"] else w["alpha_r"],
            alpha_z = w["alpha_z"],
        )
        reg.reference_model = self.make_mref(thicknesses)
        return reg

    directives__beta__seed : int = 42
    "Random seed for the beta estimator. Fixed value ensures reproducible results across runs with identical parameters. Change to any integer for a different (but still reproducible) initialization, or clear to use a random seed each run."
    directives__beta__beta0_ratio : float = 10.
    "Initial regularization strength as a multiple of the estimated optimal beta. Higher values (10–100) start with a heavily smoothed model and relax regularization gradually — this is the standard Tikhonov approach and typically converges in 20–30 iterations. Values near 1 give the data too much control immediately, leading to slow or erratic convergence. Recommended: 10–50."
    directives__beta__beta0 : float = None
    "Starting beta, used as given in place of an estimate. Leave blank (default) to estimate it: beta0_ratio times the eigenvalue estimate on a cold start, warm_factor times the start models' recorded final_beta on a warm start."
    directives__beta__warm_factor : float = 3.
    "Warm start only (startmodel__dataset): the starting beta is this factor times the final_beta the start models recorded (their median, when there are several). Above 1 it gives the regularization room to reshape the start, for example to remove line-to-line differences, before beta cools again; too high and the first iterations smooth away the fit the start brought. If no start model records final_beta, beta is estimated from beta0_ratio instead and the log says so."
    directives__beta__schedule: typing.Literal["fixed", "misfit", "none"] = "fixed"
    "How the regularization weight (beta) is reduced between Gauss-Newton iterations. 'fixed': divide by cooling_factor every cooling_rate iterations regardless of progress (the classic schedule). 'misfit': hold beta while the data misfit is still improving by more than progress_threshold per iteration, cool when it plateaus by cooling_factor (optionally scaled by the misfit ratio, see ratio_cap), never below beta_min (or beta_min_ratio times the starting beta), and stop when stall_iterations iterations of cooling improved the misfit by less than stall_progress. 'misfit' typically reaches the target in fewer iterations and stops cleanly when the data cannot be fit instead of running to max_iter. 'none': beta stays at its starting value for the whole run; with beta0 given, that is one beta for every line of a survey. Pair it with directives__target__enable False and optimizer__rel_norm_change to stop on convergence at that beta and read the misfit as QC."
    directives__beta__cooling_factor : float = 2.
    "Factor by which the regularization weight (beta) is divided at each cooling step. Default 2 halves beta each step. Larger values (4–10) cool faster and may converge in fewer iterations but risk overshooting the data misfit target. With schedule='misfit' this is the base factor, multiplied by the misfit ratio when far from the target."
    directives__beta__cooling_rate=1
    "Number of Gauss-Newton outer iterations between each beta cooling step (schedule='fixed' only). Default 1 cools every iteration. Increase to 2–3 if the inversion is oscillating or if you want more iterations at each regularization level before reducing it."
    directives__beta__progress_threshold : float = 0.10
    "schedule='misfit' only. Minimum fractional reduction of the data misfit from one iteration to the next for beta to be cooled. Below it beta is held and a stall is counted. Default 0.10 (10%)."
    directives__beta__ratio_cap : float = 1.0
    "schedule='misfit' only. If above 1, the cooling factor is multiplied by the misfit ratio (current / target) capped at this value, so a poor fit cools harder. Default 1 (off): on the stitched 1D problem the optimizer, not beta, sets the pace of misfit reduction, and larger beta steps did not buy faster convergence."
    directives__beta__beta_min_ratio : float = 1e-8
    "schedule='misfit' only. Floor on beta as a fraction of the starting (estimated) beta. Reaching it with the misfit still above target counts as a stall. Default 1e-8."
    directives__beta__stall_iterations : int = 6
    "schedule='misfit' only. Length of the window, in iterations, over which the data misfit must improve by at least stall_progress while beta is being cooled; otherwise the inversion stops with the reason in the log. Default 6."
    directives__beta__stall_progress : float = 0.05
    "schedule='misfit' only. Minimum fractional improvement of the data misfit over the stall window for the inversion to continue. Default 0.05 (5%)."
    directives__beta__beta_min: float = None
    "Absolute floor on beta: the schedule cools as usual but never below it, and holds beta there once reached, so every line of a survey can end at the same beta. A starting beta below it is raised to it. With schedule='misfit' it takes the place of beta_min_ratio. Leave blank (default) for no absolute floor."
    directives__target__enable: bool = True
    "Stop the inversion when the data misfit reaches its target (chifact times the data in use). Default True. False keeps the target for the schedule to read, but the run goes on to optimizer__rel_norm_change or max_iter, and the misfit it ends with is reported as QC."
    directives__target__chifact: float = 1.0
    "Target data misfit as a multiple of the number of data in use: phi_d target = chifact x N. Default 1, an RMS misfit of 1."
    directives__irls__enable = False
    "Enable sparse (IRLS) inversion after the smooth L2 model converges. IRLS produces a model with sharper layer boundaries by iteratively reweighting the regularization. The smooth L2 model is always produced first and saved regardless."
    directives__irls__max_iterations = 30
    "Maximum IRLS iterations after L2 convergence. Each IRLS iteration updates the reweighting and re-inverts. Typical: 10–30."
    directives__irls__minGNiter = 1
    "Minimum Gauss-Newton iterations per IRLS step before the reweighting is updated. Default 1. Increase to 2–3 for more stable IRLS convergence."
    directives__irls__fix_Jmatrix = True
    "Fix the sensitivity matrix (Jacobian) during IRLS iterations. True is faster (avoids recomputing sensitivities) and recommended for most cases. Set False only if the model changes substantially between IRLS iterations."
    directives__irls__f_min_change = 1e-3
    "IRLS convergence tolerance — minimum fractional change in the objective function between iterations. Smaller values require tighter convergence before stopping."
    directives__irls__coolingRate = 1
    "Number of IRLS iterations between each update of the IRLS reweighting factors. Default 1 updates every iteration."
    def _starting_beta(self):
        """The starting beta when it is not to be estimated, else None (see directives__beta__beta0)."""
        if self.directives__beta__beta0 is not None:
            print("Starting beta %.4g (directives__beta__beta0)" % self.directives__beta__beta0)
            return float(self.directives__beta__beta0)
        if not self.startmodel__dataset:
            return None
        recorded = [float(m.model_info["final_beta"]) for m in self._start_models()
                    if "final_beta" in m.model_info]
        recorded = [beta for beta in recorded if np.isfinite(beta) and beta > 0]
        if not recorded:
            print("Warm start: no start model records final_beta; "
                  "estimating the starting beta from directives__beta__beta0_ratio")
            return None
        beta0 = self.directives__beta__warm_factor * float(np.median(recorded))
        print("Warm start: starting beta %.4g = warm_factor %g x final_beta %.4g (median of %d start model(s))"
              % (beta0, self.directives__beta__warm_factor, np.median(recorded), len(recorded)))
        return beta0

    def make_directives(self):
        beta0 = self._starting_beta()
        if beta0 is not None:
            BetaEstimate = StartingBeta(beta0)
        elif self.directives__beta__seed:
            BetaEstimate = directives.BetaEstimate_ByEig(beta0_ratio=self.directives__beta__beta0_ratio, 
                                                         seed=self.directives__beta__seed)
            print('setting manual random seed for repeatabillity')
        else:
            BetaEstimate = directives.BetaEstimate_ByEig(
                beta0_ratio=self.directives__beta__beta0_ratio
            )
        if self.directives__beta__schedule == "none":
            schedule = None
        elif self.directives__beta__schedule == "misfit":
            schedule = MisfitDrivenBetaSchedule(
                progress_threshold=self.directives__beta__progress_threshold,
                cooling_factor=self.directives__beta__cooling_factor,
                ratio_cap=self.directives__beta__ratio_cap,
                beta_min_ratio=self.directives__beta__beta_min_ratio,
                beta_min=self.directives__beta__beta_min,
                stall_iterations=self.directives__beta__stall_iterations,
                stall_progress=self.directives__beta__stall_progress)
        else:
            schedule = simpeg.directives.BetaSchedule(coolingFactor=self.directives__beta__cooling_factor,
                                                      coolingRate=self.directives__beta__cooling_rate)
        target = TargetMisfitInUse(chifact=self.directives__target__chifact)
        target.stop = self.directives__target__enable

        dirs = [BetaEstimate]
        if self.optimizer__rel_norm_change is not None:
            if self.directives__irls__enable:
                raise ValueError(
                    "optimizer__rel_norm_change stops the smooth inversion at a held beta; with "
                    "directives__irls__enable the IRLS stop rules apply instead, so set only one"
                )
            # before the schedule, so it reads the beta each iteration was solved with
            dirs.append(RelativeNormChangeStop(self.optimizer__rel_norm_change))
        if schedule is not None:
            dirs.append(schedule)
        if self.directives__beta__beta_min is not None:
            dirs.append(BetaFloor(self.directives__beta__beta_min))
        dirs.append(target)

        #            directives.SaveOutputEveryIteration(save_txt=False),
        if self.directives__irls__enable:
            dirs.append(
                directives.Update_IRLS(
                    max_irls_iterations = self.directives__irls__max_iterations,
                    minGNiter = self.directives__irls__minGNiter,
                    fix_Jmatrix = self.directives__irls__fix_Jmatrix,
                    f_min_change = self.directives__irls__f_min_change,
                    coolingRate = self.directives__irls__coolingRate))
            dirs.append(directives.UpdatePreconditioner())

        # After every directive that changes beta, so it sees the value each
        # iteration was solved with; make_inversion_outputs writes it as final_beta.
        self._beta_recorder = RecordBeta()
        dirs.append(self._beta_recorder)
        return dirs
        
    optimizer__max_iter=50
    "Maximum number of Gauss-Newton outer iterations. The inversion will stop early if the TargetMisfit directive is satisfied (data fit is good enough). With beta0_ratio=10 and cooling_rate=1, convergence in 20–35 iterations is typical. Increase to 60–80 only if the inversion is still improving at the limit."
    optimizer__rel_norm_change: float = None
    "Stop when the objective function (phi_d + beta x phi_m) fell by less than this fraction from one iteration to the next at the same beta: converged at that beta. Named after AarhusInv's RelNormChange. Only tested between iterations with the same beta, so it suits schedule 'none', or a schedule holding beta on beta_min. Leave blank (default) for no such stop; 0.01 (1%) is a reasonable start. Not with directives__irls__enable."
    optimizer__max_iter_cg=20
    "Maximum conjugate gradient (CG) iterations for the inner linear solve at each Gauss-Newton step. Increase if you see poor model updates per outer iteration, which can indicate a poorly conditioned problem. Default 20 is sufficient for most AEM problems."
    def make_optimizer(self):
        return optimization.InexactGaussNewton(maxIter = self.optimizer__max_iter, maxIterCG=self.optimizer__max_iter_cg)
    
    def _print_final_misfit(self):
        """Print the misfit the run ended with against its target, so it reads as QC."""
        target = next(
            (
                d
                for d in self.inv.directiveList.dList
                if isinstance(d, TargetMisfitInUse)
            ),
            None,
        )
        phi_d = float(self.inv.invProb.phi_d)
        if target is None or not target.phi_d_star:
            return
        n_used = target.phi_d_star
        print(
            "##MISFIT## final phi_d %.6g = %.3g x the target %.6g; RMS misfit %.3g over %d data in use"
            % (
                phi_d,
                phi_d / target.target,
                target.target,
                np.sqrt(phi_d / n_used),
                n_used,
            )
        )

    def make_inversion(self):
        thicknesses = self.make_thicknesses()

        return inversion.BaseInversion(
            inverse_problem.BaseInvProblem(
                self.make_misfit(thicknesses),
                self.make_regularization(thicknesses),
                self.make_optimizer()),
            self.make_directives())

    def make_forward(self):
        return self.make_simulation(self.make_survey(), self.make_thicknesses())

    #: Per-sounding misfit columns an inversion writes, and that an input file may
    #: already carry from whatever produced it (Aarhus Workbench writes all three).
    #: An input's values are renamed ``input_<name>`` on the way through, so a
    #: model never shows someone else's fit under the name of its own.
    MISFIT_COLUMNS = ("resdata", "restotal", "numdata")

    def _flightlines_without_input_misfit(self):
        """A copy of the flightlines with any pre-existing misfit columns renamed.

        A copy, because ``self.xyz.flightlines`` is the input and must not be
        written to: two outputs built from the same frame would otherwise
        share - and overwrite - each other's columns.
        """
        fl = self.xyz.flightlines.copy()
        return fl.rename(columns={c: "input_" + c for c in self.MISFIT_COLUMNS if c in fl.columns})

    doi__enable: bool = True
    """Write the Christiansen and Auken (2012) depth of investigation onto every inverted model.

    The model gets the flightline columns doi_upper and doi_lower, in m below the surface,
    positive down, NaN for soundings that were not inverted. A DOI at the top of the halfspace
    is a lower bound: the halfspace alone is still above the threshold. Costs one extra
    Jacobian at the final model, about half an iteration (2.6% of a 21-iteration run on a
    VTEM line), and two with IRLS, where the smooth and the sparse model each
    get their own. The predicted data of the final model are reused. If it fails, the inversion still
    returns its models, with a warning and without the DOI columns. Method, scale and
    thresholds are documented in simpeg.electromagnetics.utils.doi_utils."""
    doi__upper: float = 1.2
    "Threshold on the cumulative sensitivity for doi_upper, the shallow, conservative DOI. Default 1.2, the top of the range the paper tested; Aarhus Workbench's DOIAbsHigh is 1.5. A larger threshold gives a shallower DOI."
    doi__lower: float = 0.6
    "Threshold on the cumulative sensitivity for doi_lower, the deeper DOI. Default 0.6, the bottom of the range the paper tested; Aarhus Workbench's DOIAbsLow is 0.75 and the paper's single threshold 0.8."
    doi__weighted: bool = False
    "False (default): a layer's sensitivity is the sum of |d ln d / d ln sigma| over the gates used, the scale Aarhus Workbench reports and the default thresholds belong to. True: each term is also divided by the gate's relative uncertainty, eq. 3 of the paper as printed; with the default thresholds the DOI then sits at or near the model base."
    doi__write_sensitivity: bool = True
    "Also write the cumulative sensitivity (dimensionless; each layer plus everything below it, at the layer top) as the layer table cumulative_sensitivity, for QC plots or for fading the model with depth."

    def _add_doi(self, xyzsparse, model, dpred):
        """Put the DOI of ``model`` [m, positive down] on its model, still in filtered sounding order.

        Warns instead of raising: the DOI is derived from the model and must never cost it.
        """
        import time
        t0 = time.time()
        try:
            W = self.data_misfit.W.diagonal()
            with np.errstate(divide="ignore"):
                rel = np.abs(1 / W / self.data_misfit.data.dobs)   # inf where W is 0: not used
            doi, S, _ = doi_christiansen_auken(
                self.data_misfit.simulation, model, rel,
                (self.doi__upper, self.doi__lower), self.doi__weighted, d_pred=dpred)
        except Exception as err:
            warnings.warn("DOI not written: %s" % err)
            return
        xyzsparse.flightlines["doi_upper"] = doi[:, 0]
        xyzsparse.flightlines["doi_lower"] = doi[:, 1]
        if self.doi__write_sensitivity:
            xyzsparse.layer_data["cumulative_sensitivity"] = pd.DataFrame(S)
        print(f"##PHASE## doi: {time.time() - t0:.2f}s")

    def inverted_model_to_xyz(self, model, thicknesses, dpred=None):
        """The model as an XYZ over all soundings (NaN where a sounding was filtered out).

        Parameters
        ----------
        model : ndarray (n_sounding * n_layer,)
            Inverted model, log conductivity [ln S/m], sounding-major.
        thicknesses : ndarray (n_layer - 1,)
            Layer thicknesses [m].
        dpred : ndarray (n_data,), optional
            Predicted data of ``model``. Given, and with ``doi__enable``, the model also gets
            its DOI (see ``doi__enable``).
        """
        xyzsparse = libaarhusxyz.XYZ()
        xyzsparse.model_info.update(self.xyz.model_info)
        xyzsparse.flightlines = self._flightlines_without_input_misfit()
        xyzsparse.layer_data["resistivity"] = 1 / np.exp(pd.DataFrame(
            model.reshape((len(self.xyz.flightlines),
                           len(model) // len(self.xyz.flightlines)))))

        dep_top = np.cumsum(np.concatenate(([0], thicknesses)))
        dep_bot = np.concatenate((dep_top[1:], [np.inf]))

        xyzsparse.layer_data["dep_top"] = pd.DataFrame(np.meshgrid(dep_top, self.xyz.flightlines.index)[0])
        xyzsparse.layer_data["dep_bot"] = pd.DataFrame(np.meshgrid(dep_bot, self.xyz.flightlines.index)[0])

        if dpred is not None and self.doi__enable:
            self._add_doi(xyzsparse, model, dpred)
        return self.xyz.unfilter(xyzsparse, layerfilter=False)
    
    @property
    def data_misfit(self):
        """The data misfit, unwrapped from v022's ComboObjectiveFunction.

        v022's BaseInvProblem always wraps the misfit as
        ComboObjectiveFunction(objfcts=[misfit]), so simulation/data/W live on
        objfcts[0] rather than directly on invProb.dmisfit.
        """
        dmisfit = self.inv.invProb.dmisfit
        return dmisfit.objfcts[0] if hasattr(dmisfit, "objfcts") else dmisfit

    def invert(self, **kw):
        """Invert the data from the XYZ file using this system description and
        inversion parameters.

        Returns a sparse model and an l2 (smooth model), both in xyz format.
        """

        self.options.update(kw)

        import cProfile, pstats, io, time
        def _t(label, fn):
            _t0 = time.time()
            _r = fn()
            print(f"##PHASE## {label}: {time.time()-_t0:.2f}s")
            return _r

        _pr = cProfile.Profile()
        _pr.enable()

        thicknesses = _t("make_thicknesses", lambda: self.make_thicknesses())
        misfit = _t("make_misfit (make_survey+make_simulation+make_data)",
                    lambda: self.make_misfit(thicknesses))
        reg = _t("make_regularization", lambda: self.make_regularization(thicknesses))
        opt = _t("make_optimizer", lambda: self.make_optimizer())
        dirs = _t("make_directives", lambda: self.make_directives())
        self.inv = inversion.BaseInversion(
            inverse_problem.BaseInvProblem(misfit, reg, opt), dirs)
        startmodel = _t("make_startmodel", lambda: self.make_startmodel(thicknesses))
        _t("inv.run (BetaEstimate + Gauss-Newton iterations)",
           lambda: self.inv.run(startmodel))
        self._print_final_misfit()

        _pr.disable()
        for _sk in ("cumulative", "tottime"):
            _s = io.StringIO()
            pstats.Stats(_pr, stream=_s).sort_stats(_sk).print_stats(45)
            print(f"##PROFILE_{_sk.upper()}##\n{_s.getvalue()}")

        self.make_inversion_outputs()
        return self.sparse, self.l2

    def make_inversion_outputs(self):
        thicknesses = self.data_misfit.simulation.thicknesses
        last_model = self.inverted_model_to_xyz(self.inv.invProb.model, thicknesses,
                                                self.inv.invProb.dpred)
        last_pred = self.forward_data_to_xyz(self.inv.invProb.dpred, inversion=True)
        self._copy_misfit(last_pred, last_model)

        self.corrected = self.forward_data_to_xyz(self.data_misfit.data.dobs, inversion=True)

        if hasattr(self.inv.invProb, "l2model"):
            self.sparse = last_model
            self.sparsepred = last_pred
            self.l2 = self.inverted_model_to_xyz(self.inv.invProb.l2model, thicknesses,
                                                 self.inv.invProb.l2dpred)
            self.l2pred = self.forward_data_to_xyz(self.inv.invProb.l2dpred, inversion=True)
            self._copy_misfit(self.l2pred, self.l2)

        else:
            self.sparse = None
            self.sparsepred = None
            self.l2 = last_model
            self.l2pred = last_pred

        if hasattr(self, '_cluster_ids'):
            # Map cluster IDs back to the full (unfiltered) sounding set through
            # the sounding filter, as FilteredXYZ.unfilter does. Not through
            # self.xyz.flightlines.index: FilteredXYZ resets it to 0..n_kept-1.
            cluster_id_full = pd.Series(np.nan, index=self._xyz.flightlines.index, dtype=float)
            cluster_id_full.loc[self.xyz.get_soundingfilter()] = self._cluster_ids.astype(float)
            for obj in [self.sparse, self.l2, self.l2pred, self.sparsepred, self.corrected]:
                if obj is not None:
                    obj.flightlines = obj.flightlines.copy()
                    obj.flightlines['cluster_id'] = cluster_id_full.values

        # final_beta is what a later warm start from these outputs reads back;
        # startmodel_report says how this run's own start was made, and smoothness_report
        # which lateral links the regularization used.
        info = dict(getattr(self, 'startmodel_report', {}))
        info.update(getattr(self, 'smoothness_report', {}))
        recorder = getattr(self, '_beta_recorder', None)
        final_beta = recorder.beta if recorder is not None else None
        if final_beta is None:   # no iteration recorded
            final_beta = getattr(self.inv.invProb, "beta", None)
        if final_beta is not None:
            info["final_beta"] = float(final_beta)
        for obj in [self.sparse, self.l2, self.l2pred, self.sparsepred, self.corrected]:
            if obj is not None:
                obj.model_info.update(info)

    def _copy_misfit(self, pred, model):
        """Put the misfit computed for a predicted-data set onto the model it belongs to.

        The question a model has to answer on its own is "how well did this fit?";
        making the reader open the synthetic to find out is how comparing two
        inversions ends up done by hand. Same sounding order, so a straight copy.
        """
        for col in self.MISFIT_COLUMNS:
            model.flightlines[col] = pred.flightlines[col].values

    def split_moments(self, resp):
        moments = []
        pos = 0
        for times in self.times:
            moments.append(resp[:,pos:pos+len(times)])
            pos += len(times)
        return moments

    def pad_times(self, xyz, times, positions):
        """Pad data in xyz with NaN:s, to have the list of gate times be
        times. times must be a superset of the times already present
        for each moment. positions must be the positions in times
        where the existing times in xyz are located.

        """
        
        new_xyz = copy.deepcopy(xyz)

        for idx, (moment_new_times, pos) in enumerate(zip(times, positions)):
            idx += 1
            times = xyz.info['gate times for channel %s' % idx]
            new_xyz.info['gate times for channel %s' % idx] = moment_new_times

            for col in xyz.layer_data.keys():
                if col.endswith("_ch%sgt" % idx):
                    new_xyz.layer_data[col] = pd.DataFrame(
                        np.nan,
                        index=new_xyz.flightlines.index,
                        columns=np.arange(len(moment_new_times)),
                        dtype=float)
                    new_xyz.layer_data[col].loc[:,pos] = xyz.layer_data[col]

        return new_xyz

    
    def forward_data_to_xyz(self, dpred, inversion=False):
        def reshape_nosplit(data):
            return data.reshape((len(self.xyz.flightlines),
                                  len(data) // len(self.xyz.flightlines)))
        def reshape(data):
            return self.split_moments(reshape_nosplit(data))
        
        xyzresp = libaarhusxyz.XYZ()
        xyzresp.model_info.update(self.xyz.model_info)
        xyzresp.flightlines = self._flightlines_without_input_misfit()
        xyzresp.layer_data = {}

        if inversion:
            uncertfilt = np.isinf(self.data_uncert_array_culled)

            derr = (self.data_misfit.data.dobs-dpred) * self.data_misfit.W.diagonal()
            with np.errstate(divide='ignore'):
                std = np.abs(1 / self.data_misfit.W.diagonal() / self.data_misfit.data.dobs)

            # dpred, dobs etc contain dummy values where uncertainty
            # is inf. Don't let them through to the file or it will
            # look funny when plotting.
            dpred = np.where(uncertfilt, np.nan, dpred)
            derr = np.where(uncertfilt, np.nan, derr)
            std = np.where(uncertfilt, np.nan, std)

            for idx, moment in enumerate(reshape(derr)):
                xyzresp.layer_data["dbdt_err_ch%sgt" % (idx + 1)] = moment

            for idx, moment in enumerate(reshape(std)):
                xyzresp.layer_data["dbdt_std_ch%sgt" % (idx + 1)] = moment

            # The misfit, in Aarhus Workbench's three columns so that a model from
            # here reads like one from there. resdata: RMS of the normalized
            # residual over the gates a sounding contributed; numdata: how many
            # that was; restotal: the same RMS over every datum in the inversion,
            # one number repeated (Workbench's restotal also folds in the model
            # constraints; ours is data-only, which is what an operator compares).
            derrall = reshape_nosplit(derr)
            numdata = (~np.isnan(derrall)).sum(axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                xyzresp.flightlines['resdata'] = np.sqrt(np.nansum(derrall**2, axis=1) / numdata)
            xyzresp.flightlines['numdata'] = numdata
            xyzresp.flightlines['restotal'] = float(np.sqrt(np.nanmean(derrall**2)))

        dpred = -dpred / self.xyz.model_info.get("scalefactor", 1)
        
        for idx, moment in enumerate(reshape(dpred)):
            xyzresp.layer_data["dbdt_ch%sgt" % (idx + 1)] = moment
                            
        # XYZ assumes all receivers have the same times
        for idx, t in enumerate(self.times):
            xyzresp.model_info["gate times for channel %s" % (idx + 1)] = list(t)

        return self.xyz.unfilter(self.pad_times(xyzresp, self.times_full, self.times_filter), layerfilter=False)
    
    def forward(self, **kw):
        """Does a forward modelling of the model in the XYZ file using
        this system description. Returns data in xyz format."""
        # self.inv.invProb.dmisfit.simulation

        self.options.update(kw)

        self.sim = self.make_forward()

        model_cond=np.log(1/self.xyz.resistivity.values)
        resp = self.sim.dpred(model_cond.flatten())

        return self.forward_data_to_xyz(resp)
