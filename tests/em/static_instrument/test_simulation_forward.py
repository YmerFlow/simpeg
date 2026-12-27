"""Choosing the forward: the ``simulation__*`` parameters, their defaults, the GEX wiring.

``simulation__forward`` picks simpeg's own stitched forward or anemone's. The defaults
of that parameter and of the three that go with it come from ``YMERFLOW_SIMULATION_*``
variables, so an environment built for one forward runs it without every job saying so.

The wiring from a GEX to the anemone backend is checked with a stand-in backend that
records what it was built from, so those tests need neither torch nor anemone. The
last test, an inversion from start to end with the real backend, is skipped without
them. The backend's own numbers are tested in ``tests/em/tdem/test_anemone_backend.py``.
"""

import sys
import types

import numpy as np
import pandas as pd
import pytest

import libaarhusxyz
from pymatsolver import SolverLU

import simpeg.electromagnetics.time_domain as tdem
from simpeg.electromagnetics.utils.static_instrument import base, dual

N_SOUNDINGS, N_GATES = 3, 4
ALTITUDES = np.array([42.0, 30.0, 35.0])  # [m] above the ground, lowest in the middle
BACKEND_MODULE = "simpeg.electromagnetics.time_domain.anemone_backend"

# An 8-point loop like a SkyTEM frame [m], and a two-point ramp-off waveform
LOOP = np.array([[-12.64, -2.1], [-6.14, -8.6], [6.14, -8.6], [11.41, -3.33],
                 [11.41, 3.33], [6.14, 8.6], [-6.14, 8.6], [-12.64, 2.1]])
TWO_POINT = np.array([[-1e-3, 1.0], [0.0, 0.0]])


class FakeGEX:
    """The smallest dual-moment GEX the system and the anemone wiring can read.

    ``lm_first_open`` [s] is when the first LM gate opens; a value at or below 0
    gives a gate the anemone forward cannot compute.
    """

    def __init__(self, lm_first_open=4e-6, loop=LOOP):
        self.General = {"TxLoopArea": 342.0,
                        "RxCoilPosition": np.array([-13.25, 0.0, -2.0]),
                        "RxCoilLPFilter": np.array([0.99, 210e3]),
                        "WaveformLMPoint": TWO_POINT, "WaveformHMPoint": TWO_POINT}
        if loop is not None:
            self.General["TxLoopPoint"] = loop
        self.gex_dict = {"General": self.General}
        channels = {1: ("LM", 2736.0, 1e-6), 2: ("HM", 451440.0, 0.01)}
        for ch, (moment, dipole, damping) in channels.items():
            self.gex_dict["Channel%d" % ch] = {
                "TransmitterMoment": moment, "ReceiverPolarizationXYZ": "Z",
                "ApproxDipoleMoment": dipole, "GateFactor": 1.0, "NoGates": N_GATES,
                "TiBLowPassFilter": np.array([1.0, 300e3]),
                "PrimaryFieldDampingFactor": damping}
        # gate windows [s]: open, close; the center is the middle of the window
        self._open = {1: np.array([lm_first_open, 1e-5, 3e-5, 1e-4]),
                      2: np.array([7e-5, 2e-4, 6e-4, 2e-3])}

    def gate_times(self, channel):
        gate_open = self._open[channel]
        gate_close = gate_open * 1.5 if gate_open[0] > 0 else np.abs(gate_open) * 1.5 + 1e-6
        return np.column_stack([(gate_open + gate_close) / 2, gate_open, gate_close])


def make_system(gex=None, first_lm_gate_in_use=True, **options):
    """A three-sounding dual-moment system on a FakeGEX, with the given options."""
    xyz = libaarhusxyz.XYZ()
    xyz.flightlines = pd.DataFrame({
        "x": np.arange(N_SOUNDINGS, dtype=float), "y": np.zeros(N_SOUNDINGS),
        "alt": ALTITUDES, "line_no": np.zeros(N_SOUNDINGS, dtype=int),
        "tilt_x": np.zeros(N_SOUNDINGS), "tilt_y": np.zeros(N_SOUNDINGS)})
    for ch in (1, 2):
        xyz.layer_data["dbdt_ch%dgt" % ch] = pd.DataFrame(np.full((N_SOUNDINGS, N_GATES), 1e-9))
        xyz.layer_data["dbdt_std_ch%dgt" % ch] = pd.DataFrame(np.full((N_SOUNDINGS, N_GATES), 0.05))
        in_use = np.ones((N_SOUNDINGS, N_GATES), dtype=bool)
        if ch == 1 and not first_lm_gate_in_use:
            in_use[:, 0] = False
        xyz.layer_data["dbdt_inuse_ch%dgt" % ch] = pd.DataFrame(in_use)

    class System(dual.MeasuredTEMXYZSystem):
        pass
    System.gex = FakeGEX() if gex is None else gex
    return System(xyz, validate=False, simulation__parallel=False,
                  gate_filter__start_lm=0, gate_filter__end_lm=N_GATES,
                  gate_filter__start_hm=0, gate_filter__end_hm=N_GATES, **options)


class RecordingBackend:
    """Stands in for AnemoneBackend: keeps what it was built from, returns zeros."""

    def __init__(self, loop_xy, receiver_position, channels, **kwargs):
        self.loop_xy, self.receiver_position = loop_xy, receiver_position
        self.channels, self.kwargs = channels, kwargs
        self.n_gate = sum(len(channel["gate_open"]) for channel in channels)

    def response(self, sigma, thicknesses, heights):
        return np.zeros((len(heights), self.n_gate))

    def dresponse_dsigma(self, sigma, thicknesses, heights):
        return np.zeros((len(heights), self.n_gate, sigma.shape[1]))


@pytest.fixture
def recording_backend(monkeypatch):
    """Put a stand-in ``anemone_backend`` module where the system imports it from."""
    module = types.ModuleType(BACKEND_MODULE)
    module.AnemoneBackend = RecordingBackend
    monkeypatch.setitem(sys.modules, BACKEND_MODULE, module)
    monkeypatch.setattr(tdem, "anemone_backend", module, raising=False)
    return module


# ---- defaults from the environment ------------------------------------------------------
def test_defaults_with_nothing_set():
    assert base.simulation_defaults({}) == {
        "forward": "simpeg", "device": "cpu", "dtype": "float64", "batch_size": 0}


def test_defaults_follow_the_environment():
    environ = {"YMERFLOW_SIMULATION_FORWARD": "anemone",
               "YMERFLOW_SIMULATION_DEVICE": "cuda",
               "YMERFLOW_SIMULATION_DTYPE": "mixed",
               "YMERFLOW_SIMULATION_BATCH_SIZE": "64"}
    assert base.simulation_defaults(environ) == {
        "forward": "anemone", "device": "cuda", "dtype": "mixed", "batch_size": 64}


def test_an_empty_variable_counts_as_unset():
    assert base.simulation_defaults({"YMERFLOW_SIMULATION_FORWARD": " "})["forward"] == "simpeg"


@pytest.mark.parametrize("name, value", [
    ("FORWARD", "aarhusinv"), ("DEVICE", "gpu"), ("DTYPE", "float16"),
    ("BATCH_SIZE", "many"), ("BATCH_SIZE", "-4")])
def test_an_unknown_value_names_the_variable(name, value):
    with pytest.raises(ValueError, match="YMERFLOW_SIMULATION_%s is '%s'" % (name, value)):
        base.simulation_defaults({"YMERFLOW_SIMULATION_" + name: value})


def test_the_parameters_default_to_what_was_read_at_import():
    """The class attributes are the defaults the platform's forms show."""
    read = base._SIMULATION_DEFAULTS
    assert base.XYZSystem.simulation__forward == read["forward"]
    assert base.XYZSystem.simulation__device == read["device"]
    assert base.XYZSystem.simulation__dtype == read["dtype"]
    assert base.XYZSystem.simulation__batch_size == read["batch_size"]


# ---- which simulation gets built --------------------------------------------------------
def test_simpeg_forward_builds_the_stitched_simulation():
    system = make_system(simulation__forward="simpeg")
    sim = system.make_simulation(system.make_survey(), system.make_thicknesses())
    assert type(sim) is tdem.Simulation1DLayeredStitched


def test_an_unknown_forward_is_refused():
    system = make_system(simulation__forward="aarhusinv")
    with pytest.raises(ValueError, match="simulation__forward is 'aarhusinv'"):
        system.make_simulation(system.make_survey(), system.make_thicknesses())


def test_a_system_without_a_gex_refuses_the_anemone_forward():
    """The base system has no loop, gate windows or filters to give anemone."""
    with pytest.raises(NotImplementedError, match="does not describe its instrument by a GEX"):
        base.XYZSystem.make_anemone_simulation(object.__new__(base.XYZSystem), None, None)


def test_anemone_without_its_packages_names_the_missing_one(monkeypatch):
    """A missing torch is reported as torch, with what to install."""
    # make ``import torch`` fail here whether or not torch is installed, and make
    # sure the backend module is imported afresh
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, BACKEND_MODULE, raising=False)
    monkeypatch.delattr(tdem, "anemone_backend", raising=False)
    system = make_system(simulation__forward="anemone")
    with pytest.raises(ImportError, match=r"torch is not installed .* simpeg\[anemone\]"):
        system.make_simulation(system.make_survey(), system.make_thicknesses())


# ---- what the anemone backend is built from ---------------------------------------------
def test_anemone_backend_is_built_from_the_gex(recording_backend):
    system = make_system(simulation__forward="anemone", simulation__device="cuda",
                         simulation__dtype="mixed", simulation__batch_size=16,
                         simulation__n_cpu=3)
    thicknesses = system.make_thicknesses()
    sim = system.make_simulation(system.make_survey(), thicknesses)

    assert type(sim) is tdem.Simulation1DLayeredStitchedExternal
    backend = sim.backend
    # the polygon loop, and the receiver with its sign in x and its height made positive
    np.testing.assert_allclose(backend.loop_xy, LOOP)
    np.testing.assert_allclose(backend.receiver_position, (-13.25, 0.0, 2.0))
    # per channel: the gate windows, the waveform, both filters, the primary field
    gex = system.gex
    for channel, number, damping in zip(backend.channels, (1, 2), (1e-6, 0.01)):
        np.testing.assert_allclose(channel["gate_open"], gex.gate_times(number)[:, 1])
        np.testing.assert_allclose(channel["gate_close"], gex.gate_times(number)[:, 2])
        np.testing.assert_allclose(channel["waveform"], TWO_POINT)
        assert channel["filters"] == [(0.99, 210e3), (1.0, 300e3)]
        assert channel["primary_factor"] == damping
    # the lowest altitude is the reference height; the area is the GEX's
    assert backend.kwargs == dict(
        reference_height=30.0, moment_area=342.0, device="cuda", dtype="mixed",
        batch_size=16, n_threads=3)
    # the inversion takes the simulation's solver for the regularization, so it is the
    # one simulation__solver names, as for simpeg's forward
    assert sim.solver is SolverLU
    # every gate is computed, and the model is log conductivity, as for simpeg's forward
    assert sim.data_computed.all()
    n_layer = len(thicknesses) + 1
    assert sim.dpred(np.zeros(N_SOUNDINGS * n_layer)).shape == (N_SOUNDINGS * 2 * N_GATES,)


def test_receiver_filters_switched_off_reach_the_backend(recording_backend):
    system = make_system(simulation__forward="anemone", simulation__receiver_filters=False)
    sim = system.make_simulation(system.make_survey(), system.make_thicknesses())
    assert [channel["filters"] for channel in sim.backend.channels] == [[], []]


def test_a_gate_opening_before_zero_is_left_out_when_not_in_use(recording_backend):
    system = make_system(gex=FakeGEX(lm_first_open=-1e-6), first_lm_gate_in_use=False,
                         simulation__forward="anemone")
    sim = system.make_simulation(system.make_survey(), system.make_thicknesses())
    # the backend gets three LM gates; the simulation still has four, the first one 0
    assert len(sim.backend.channels[0]["gate_open"]) == N_GATES - 1
    np.testing.assert_array_equal(
        sim.data_computed, [False, True, True, True, True, True, True, True])


def test_a_gate_opening_before_zero_that_is_in_use_is_refused(recording_backend):
    system = make_system(gex=FakeGEX(lm_first_open=-1e-6), simulation__forward="anemone")
    with pytest.raises(ValueError, match=r"these are in use: channel 1 gate 0 \(counted from 0\)"):
        system.make_simulation(system.make_survey(), system.make_thicknesses())


def test_a_gex_without_a_loop_polygon_is_refused(recording_backend):
    system = make_system(gex=FakeGEX(loop=None), simulation__forward="anemone")
    with pytest.raises(ValueError, match="declares no TxLoopPoint"):
        system.make_simulation(system.make_survey(), system.make_thicknesses())


# ---- from start to end ------------------------------------------------------------------
def test_an_inversion_with_the_anemone_forward_fits_its_own_data(capsys):
    """Data of a 20 ohm.m halfspace, made with the anemone forward, are fit by it.

    The whole path the platform runs: the system builds the simulation from the GEX,
    the inversion starts (which takes the simulation's solver), iterates on the
    backend's response and Jacobian, and writes its model.
    """
    pytest.importorskip("torch")
    pytest.importorskip("anemone")
    options = dict(simulation__forward="anemone", simulation__n_cpu=1)

    # the data: the response of 20 ohm.m everywhere, in the file's sign and units
    truth = make_system(**options)
    thicknesses = truth.make_thicknesses()
    n_layer = len(thicknesses) + 1
    sim = truth.make_simulation(truth.make_survey(), thicknesses)
    log_sigma = np.full(N_SOUNDINGS * n_layer, np.log(1 / 20.0))  # ln [S/m]
    response = -sim.dpred(log_sigma).reshape(N_SOUNDINGS, 2 * N_GATES)
    assert np.all(response > 0)  # a decay is positive in the file's sign

    system = make_system(
        directives__beta__schedule="none", directives__beta__beta0=10.0,
        directives__target__enable=False, optimizer__rel_norm_change=0.05,
        optimizer__max_iter=15, doi__enable=False, **options)
    system._xyz.layer_data["dbdt_ch1gt"] = pd.DataFrame(response[:, :N_GATES])
    system._xyz.layer_data["dbdt_ch2gt"] = pd.DataFrame(response[:, N_GATES:])
    system.invert()

    simulation = system.inv.invProb.dmisfit.objfcts[0].simulation
    assert type(simulation) is tdem.Simulation1DLayeredStitchedExternal
    # from 100 ohm.m, the start, to 20 ohm.m: within 5 % where the data see the ground,
    # which is the upper layers
    resistivity = system.l2.layer_data["resistivity"].to_numpy()
    np.testing.assert_allclose(resistivity[:, :5], 20.0, rtol=0.05)
