"""Tests of the anemone backend: its numbers, against anemone itself and against simpeg.

Skipped where torch or anemone is not installed. Everything is synthetic: a small
dual-moment system with an offset receiver, made up here.

What is checked
---------------
- The backend's operator and calls against anemone's own two-moment ``Forward``.
- The height rescale: exact when no kernel point is dropped, and what anemone's
  tolerance costs over 50 m of height; the height derivative; a call below the
  reference height.
- The Jacobian through the simulation class: finite differences, simpeg's derivative
  test, the adjoint test, with and without the heights in the model.
- Known answers: a loop on a halfspace against the closed form, and a loop at flight
  height over layers against simpeg's own forward.
- The precision modes and the devices.
"""

import numpy as np
import pytest
from scipy.constants import mu_0
from scipy.integrate import quad
from scipy.special import erf

torch = pytest.importorskip("torch")
pytest.importorskip("anemone")

from anemone.forwards import Forward  # noqa: E402
from anemone.system import ButterworthFilter, Loop, Receiver, Waveform  # noqa: E402

import simpeg.electromagnetics.time_domain as tdem  # noqa: E402
from simpeg import maps, tests  # noqa: E402
from simpeg.electromagnetics.time_domain import anemone_backend  # noqa: E402
from simpeg.electromagnetics.time_domain.anemone_backend import (  # noqa: E402
    AnemoneBackend,
    GaussianRLCFilter,
    polygon_area,
)
from simpeg.electromagnetics.time_domain.receivers import (  # noqa: E402
    gex_low_pass_response,
)

from .test_simulation_1d_stitched_external import (  # noqa: E402
    HEIGHTS,
    N_DATA,
    N_LAYER,
    N_SOUNDING,
    TIMES,
    make_simulation,
    start_model,
)

# ---- a small dual-moment system ---------------------------------------------------------
# An 8-point loop like a helicopter frame [m], the receiver behind it and 2 m above it
LOOP = np.array(
    [
        [-12.64, -2.1],
        [-6.14, -8.6],
        [6.14, -8.6],
        [11.41, -3.33],
        [11.41, 3.33],
        [6.14, 8.6],
        [-6.14, 8.6],
        [-12.64, 2.1],
    ]
)
RECEIVER = (-13.25, 0.0, 2.0)

# Trapezoid waveforms: time [s], current as a fraction of the peak. Low moment with a
# fast ramp-off, high moment with a slower one.
WAVEFORM_LM = np.array([[-1.0e-3, 0.0], [-9.0e-4, 1.0], [0.0, 1.0], [3.0e-6, 0.0]])
WAVEFORM_HM = np.array([[-8.0e-3, 0.0], [-7.0e-3, 1.0], [0.0, 1.0], [4.0e-5, 0.0]])

# Gate windows [s] around the test survey's gate centers: 5 low-moment, 7 high-moment
GATE_OPEN = [np.asarray(t) * 0.9 for t in TIMES]
GATE_CLOSE = [np.asarray(t) * 1.1 for t in TIMES]

# The first high-moment gate opens inside the ramp-off, as early gates of a real system
# do. There the primary field and the ground's response have opposite signs and nearly
# cancel, so it is the hard gate for every tolerance below.
AFTER_RAMP = np.concatenate(
    [GATE_OPEN[0] > WAVEFORM_LM[-1, 0], GATE_OPEN[1] > WAVEFORM_HM[-1, 0]]
)

FILTERS = [(0.99, 210e3), (1.0, 300e3)]  # coil (Gaussian-RLC), board (first order)
THICKNESSES = 2.0 * 1.3 ** np.arange(N_LAYER - 1)  # [m], as the test simulation's


def make_channels(filters=FILTERS, primary_factor=0.01):
    """The two channels of the test system, in the backend's format."""
    return [
        dict(
            gate_open=GATE_OPEN[0],
            gate_close=GATE_CLOSE[0],
            waveform=WAVEFORM_LM,
            filters=filters,
            primary_factor=primary_factor,
        ),
        dict(
            gate_open=GATE_OPEN[1],
            gate_close=GATE_CLOSE[1],
            waveform=WAVEFORM_HM,
            filters=filters,
            primary_factor=primary_factor,
        ),
    ]


def make_backend(reference_height=30.0, channels=None, **kwargs):
    """The backend of the test system at a reference height [m]."""
    return AnemoneBackend(
        LOOP,
        RECEIVER,
        make_channels() if channels is None else channels,
        reference_height=reference_height,
        **kwargs,
    )


def conductivities(seed=4):
    """``(N_SOUNDING, N_LAYER)`` conductivities [S/m] between 5 mS/m and 0.2 S/m."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.005, 0.2, (N_SOUNDING, N_LAYER))


@pytest.fixture(scope="module")
def backend():
    """One float64 CPU backend at 30 m, shared by the tests that only call it."""
    return make_backend()


@pytest.fixture(scope="module")
def every_point():
    """The same at 30 m with no kernel point dropped: the reference for the tolerance.

    A quarter of a million kernel points, so it takes one sounding per call.
    """
    return make_backend(tolerance=None, batch_size=1)


def regular_polygon(n_vertex, area):
    """``(n_vertex, 2)`` vertices [m] of a regular polygon of ``area`` [m²] at the origin."""
    radius = np.sqrt(2 * area / (n_vertex * np.sin(2 * np.pi / n_vertex)))
    angle = 2 * np.pi * np.arange(n_vertex) / n_vertex
    return radius * np.column_stack([np.cos(angle), np.sin(angle)])


# ---- the filter -------------------------------------------------------------------------
def test_gaussian_rlc_filter_matches_simpegs_response():
    """The coil filter is the response simpeg's forward applies, and has its poles."""
    cutoff, damping = 210e3, 0.99
    one = GaussianRLCFilter(cutoff, damping)
    frequencies = np.logspace(2, 7, 60)  # [Hz]
    ours = one(torch.as_tensor(frequencies)).numpy()
    np.testing.assert_allclose(
        ours, gex_low_pass_response(frequencies, damping, cutoff), rtol=1e-12
    )
    # the poles are the roots of the response's denominator
    s = one.poles() / (2 * np.pi * cutoff)
    np.testing.assert_allclose(s**2 + 2 * damping * s + 1, 0, atol=1e-12)
    # step-off: 1 before the step, decaying to 0 well after it
    t = torch.tensor([-1e-6, 0.0, 1e-4])  # [s]
    response = one.stepoff_response(t).numpy()
    np.testing.assert_allclose(response[:2], 1.0)
    assert abs(response[2]) < 1e-12


def test_polygon_area():
    assert polygon_area([[0, 0], [4, 0], [4, 3], [0, 3]]) == 12.0
    assert polygon_area([[0, 0], [0, 3], [4, 3], [4, 0]]) == 12.0  # the other way round


# ---- against anemone itself -------------------------------------------------------------
@pytest.mark.parametrize("with_filter", [True, False])
def test_backend_matches_anemones_two_moment_forward(with_filter):
    """The backend's operator and calls give what anemone's own ``lm + hm`` gives.

    At the reference height the height factor is 1, so this checks the setup (one
    operator for both channels), the response, the primary field and the derivative
    in conductivity against anemone's own path through the same pieces.
    """
    height = 30.0
    # anemone's forward, built as its own from_gex builds a two-moment system
    x = np.append(LOOP[:, 0], LOOP[0, 0])
    y = np.append(LOOP[:, 1], LOOP[0, 1])
    loop = Loop(x, y, np.full(x.shape, height))
    receiver = Receiver(RECEIVER[0], RECEIVER[1], height + RECEIVER[2])
    board = ButterworthFilter(300e3, 1) if with_filter else None
    forwards = []
    for i, waveform in enumerate((WAVEFORM_LM, WAVEFORM_HM)):
        forwards.append(
            Forward(
                loop,
                receiver,
                torch.as_tensor(GATE_OPEN[i]),
                waveform=Waveform(
                    torch.as_tensor(waveform[:, 0]), torch.as_tensor(waveform[:, 1])
                ),
                filterfunc=board,
                t_end=torch.as_tensor(GATE_CLOSE[i]),
                do_setup=False,
            )
        )
    both = forwards[0] + forwards[1]

    # the backend: all of the primary field, and no division by the area, to compare
    ours = make_backend(
        reference_height=height,
        channels=make_channels(
            filters=[(1.0, 300e3)] if with_filter else [], primary_factor=1.0
        ),
        moment_area=1.0,
    )
    assert ours.n_kernel == both.H2t.shape[1]

    sigma = conductivities()
    heights = np.full(N_SOUNDING, height)
    rho = torch.as_tensor(1.0 / sigma.T)  # (n_layer, n_model) [ohm.m]
    thick = torch.as_tensor(THICKNESSES)

    theirs = both(rho, thick).numpy()  # (n_model, n_gate), anemone's sign
    response = ours.response(sigma, THICKNESSES, heights)
    np.testing.assert_allclose(anemone_backend.SIGN * response, theirs, rtol=1e-9)

    # anemone's Jacobian is in resistivity, (n_model, n_layer, n_gate);
    # d/d(rho) = -sigma**2 * d/d(sigma)
    theirs = both(rho, thick, jac=True).numpy().transpose(0, 2, 1)
    dsigma = ours.dresponse_dsigma(sigma, THICKNESSES, heights)
    in_rho = anemone_backend.SIGN * dsigma * (-(sigma**2))[:, None, :]
    np.testing.assert_allclose(
        in_rho, theirs, rtol=1e-8, atol=1e-12 * np.abs(theirs).max()
    )


def test_a_channel_without_a_filter_beside_one_with():
    """Channels may differ in their filters: each gets its own, in one operator.

    anemone's own two-moment forward needs the same filter on both. The backend joins
    the channels itself, so the unfiltered channel beside a filtered one must give
    what it gives beside another unfiltered one.
    """
    sigma = conductivities()
    mixed = make_channels(filters=[])
    mixed[1]["filters"] = [(1.0, 300e3)]
    n_lm = len(TIMES[0])
    response = make_backend(channels=mixed).response(sigma, THICKNESSES, HEIGHTS)
    plain = make_backend(channels=make_channels(filters=[])).response(
        sigma, THICKNESSES, HEIGHTS
    )
    filtered = make_backend(channels=make_channels(filters=[(1.0, 300e3)])).response(
        sigma, THICKNESSES, HEIGHTS
    )
    np.testing.assert_allclose(response[:, :n_lm], plain[:, :n_lm], rtol=1e-5)
    np.testing.assert_allclose(response[:, n_lm:], filtered[:, n_lm:], rtol=1e-5)


def test_soundings_do_not_depend_on_the_chunks(backend):
    """A call in chunks of 2 equals one sounding at a time: the chunks are invisible."""
    sigma = conductivities()
    chunked = make_backend(batch_size=2)
    together = chunked.response(sigma, THICKNESSES, HEIGHTS)
    assert together.shape == (N_SOUNDING, N_DATA) and together.dtype == np.float64
    for i in range(N_SOUNDING):
        alone = backend.response(sigma[i : i + 1], THICKNESSES, HEIGHTS[i : i + 1])
        np.testing.assert_allclose(together[i], alone[0], rtol=1e-12)
    # a decay is negative in simpeg's sign; the gate inside the ramp is not a decay
    assert AFTER_RAMP.sum() == N_DATA - 1
    assert np.all(together[:, AFTER_RAMP] < 0)


# ---- height -----------------------------------------------------------------------------
def test_height_rescale_is_exact_with_every_kernel_point(every_point):
    """The operator at 30 m, rescaled to 45 and 80 m, is a setup at that height."""
    sigma = conductivities()[:1]
    for height in (45.0, 80.0):
        heights = np.array([height])
        fresh = make_backend(reference_height=height, tolerance=None, batch_size=1)
        np.testing.assert_allclose(
            every_point.response(sigma, THICKNESSES, heights),
            fresh.response(sigma, THICKNESSES, heights),
            rtol=1e-12,
        )
    assert every_point.n_setup == 1  # never set up again: no height was below 30 m


def test_what_the_tolerance_costs_over_50_m_of_height(backend, every_point):
    """anemone's default tolerance, at 30 m and rescaled to 45 and 80 m.

    Against the operator with every kernel point, the gates after the ramps are within
    5e-4 at every height (measured: up to 2e-4, at the latest gate, with no trend in
    height). The gate inside the ramp passes through zero between these heights, so a
    relative difference means nothing there: it is held to 2 % of the largest response
    in its channel instead (measured: up to 1 %).
    """
    sigma = conductivities()
    n_lm = len(TIMES[0])
    for height in (30.0, 45.0, 80.0):
        heights = np.full(N_SOUNDING, height)
        ours = backend.response(sigma, THICKNESSES, heights)
        reference = every_point.response(sigma, THICKNESSES, heights)
        np.testing.assert_allclose(
            ours[:, AFTER_RAMP], reference[:, AFTER_RAMP], rtol=5e-4
        )
        scale = np.abs(reference[:, n_lm:]).max(axis=1, keepdims=True)
        in_ramp = (ours - reference)[:, ~AFTER_RAMP]
        assert np.all(np.abs(in_ramp) < 0.02 * scale)
    assert backend.n_setup == 1


def test_height_derivative_against_finite_differences(backend):
    sigma = conductivities()
    heights = np.array([35.0, 50.0, 80.0])
    step = 0.01  # [m]
    up = backend.response(sigma, THICKNESSES, heights + step)
    down = backend.response(sigma, THICKNESSES, heights - step)
    analytic = backend.dresponse_dheight(sigma, THICKNESSES, heights)
    np.testing.assert_allclose(analytic, (up - down) / (2 * step), rtol=1e-6)
    # higher up the signal is weaker: the (negative) decay moves toward 0
    assert np.all(analytic[:, AFTER_RAMP] > 0)


def test_a_call_below_the_reference_height_sets_up_again():
    sigma = conductivities()
    heights = np.array([25.0, 40.0, 30.0])
    ours = make_backend(reference_height=30.0, reference_margin=1.0)
    response = ours.response(sigma, THICKNESSES, heights)
    assert ours.n_setup == 2
    assert ours.reference_height == 24.0  # the lowest height less the margin
    fresh = make_backend(reference_height=24.0).response(sigma, THICKNESSES, heights)
    np.testing.assert_allclose(response, fresh, rtol=1e-12)


# ---- through the simulation class -------------------------------------------------------
def test_simulation_data_are_the_backends(backend):
    """Low moment before high moment, sounding by sounding, each at its own height."""
    sim = make_simulation(backend)
    m = start_model()
    data = sim.dpred(m).reshape(N_SOUNDING, N_DATA)
    sigma = np.exp(m).reshape(N_SOUNDING, N_LAYER)
    for i in range(N_SOUNDING):
        alone = backend.response(sigma[i : i + 1], THICKNESSES, HEIGHTS[i : i + 1])
        np.testing.assert_allclose(data[i], alone[0], rtol=1e-12)
    # the first 5 are the low moment's gates: its ramp is faster, so its early
    # gates are the largest in the sounding
    n_lm = len(TIMES[0])
    assert np.abs(data[:, :n_lm]).max() == np.abs(data).max()


def test_jacobian_against_finite_differences(backend):
    """``getJ`` is d(data)/d(sigma) by central differences, layer by layer."""
    sim = make_simulation(backend)
    m = start_model()
    J = sim.getJ(m)
    sigma = np.exp(m)
    for i in range(N_SOUNDING):
        for layer in range(N_LAYER):
            index = i * N_LAYER + layer
            step = 1e-4 * sigma[index]  # [S/m]
            up, down = sigma.copy(), sigma.copy()
            up[index] += step
            down[index] -= step
            diff = (sim.dpred(np.log(up)) - sim.dpred(np.log(down))) / (2 * step)
            diff = diff.reshape(N_SOUNDING, N_DATA)[i]
            np.testing.assert_allclose(
                J[i]["ds"][:, layer],
                diff,
                rtol=1e-5,
                atol=1e-7 * np.abs(J[i]["ds"]).max(),
            )


@pytest.mark.parametrize("invert_height", [False, True])
def test_derivative_and_adjoint(backend, invert_height):
    """simpeg's derivative test through the maps and the adjoint test."""
    sim = make_simulation(backend, invert_height=invert_height)
    m = start_model(invert_height)

    def function_and_derivative(model):
        return sim.dpred(model), lambda v: sim.Jvec(model, v)

    rng = np.random.default_rng(3)
    assert tests.check_derivative(
        function_and_derivative,
        m,
        num=4,
        dx=0.1 * rng.standard_normal(m.size),
        plotIt=False,
        random_seed=5,
    )

    v = rng.standard_normal(m.size)
    w = rng.standard_normal(sim.survey.nD)
    np.testing.assert_allclose(w @ sim.Jvec(m, v), v @ sim.Jtvec(m, w), rtol=1e-10)


# ---- known answers ----------------------------------------------------------------------
def test_loop_on_a_halfspace_against_the_closed_form():
    """A loop on the ground with the receiver at its center, over a halfspace.

    The one case with a closed form. After a step-off of 1 A in a circular loop of
    radius a on a halfspace of conductivity sigma, at the loop's center
    (Ward and Hohmann, 1988, eq. 4.98)::

        dBz/dt = -1 / (sigma a^3) * (3 erf(x) - 2 / sqrt(pi) * x (3 + 2 x^2) exp(-x^2)),
        x = a sqrt(mu0 sigma / (4 t)).

    A linear ramp averages this over the ramp. The backend gets a 16-sided polygon of
    the circle's area, 1 cm above the ground (it takes no height of 0). It is within
    1.2 % at every gate from 10 µs to 3 ms (measured: -0.3 % to +0.8 %; simpeg's own
    forward is within 0.6 % here). This fixes the backend's sign and scale without
    leaning on another forward code.
    """
    radius, sigma, height = 10.0, 0.02, 0.01  # [m], [S/m], [m]
    area = np.pi * radius**2  # [m²]
    times = np.logspace(-5, -2.5, 12)  # gate centers [s]
    on, ramp = 0.1, 2.5e-6  # [s]: time the current is on, length of the ramp-off
    waveform = np.array([[-on, 0.0], [-0.9 * on, 1.0], [0.0, 1.0], [ramp, 0.0]])

    def step(time):
        """dBz/dt [T/s] at the center, ``time`` [s] after a 1 A step-off."""
        x = radius * np.sqrt(mu_0 * sigma / (4 * time))
        bracket = 3 * erf(x) - 2 / np.sqrt(np.pi) * x * (3 + 2 * x**2) * np.exp(-(x**2))
        return -bracket / (sigma * radius**3)

    def expected(time):
        """The same after the linear ramp-off: the step response averaged over the ramp.

        The ramp-on 0.1 s earlier is left out: it adds less than 0.02 % at these gates.
        """
        return quad(step, time - ramp, time, epsabs=0, epsrel=1e-6)[0] / ramp

    closed_form = np.array([expected(time) for time in times]) / area  # per unit moment
    assert np.all(closed_form < 0)  # a decay, in simpeg's sign

    ours = AnemoneBackend(
        regular_polygon(16, area),
        (0.0, 0.0, 0.0),
        [
            dict(
                gate_open=times * 0.999,
                gate_close=times * 1.001,
                waveform=waveform,
                filters=[],
                primary_factor=0.0,
            )
        ],
        reference_height=height,
    )
    response = ours.response(
        np.array([[sigma, sigma]]), np.array([30.0]), np.array([height])
    )[0]
    np.testing.assert_allclose(response, closed_form, rtol=0.012)


@pytest.mark.parametrize("n_vertex", [40, 16])
@pytest.mark.parametrize(
    "sigma, thicknesses",
    [
        ([0.02, 0.02], [30.0]),  # a 50 ohm.m halfspace, written as two layers
        ([0.02, 0.1, 0.005], [30.0, 50.0]),  # a conductor between two resistors
    ],
)
def test_circular_loop_against_simpeg(n_vertex, sigma, thicknesses):
    """A loop at flight height, central receiver: the backend against simpeg's forward.

    simpeg models a ``CircularLoop`` carrying unit moment and samples the gate
    centers. The backend gets a regular polygon of the same area and narrow gate
    windows. Up to 50 µs the two agree within 0.1 %, which checks the height, the
    layers and the scale. Later they drift apart, to 2 % at 3 ms over the layered
    model (measured), which is the two codes' own accuracy: against the closed form
    of the test above each is within 1 %, on opposite sides at late times.
    """
    radius, height = 10.0, 30.0  # [m]
    area = np.pi * radius**2  # [m²]
    times = np.logspace(-5, -2.5, 12)  # gate centers [s], from 10 µs
    waveform = np.array([[-1.0e-3, 0.0], [-9.0e-4, 1.0], [0.0, 1.0], [2.5e-6, 0.0]])

    # simpeg: one sounding, unit moment
    receiver = tdem.receivers.PointMagneticFluxTimeDerivative(
        np.array([0.0, 0.0, height]), times, "z"
    )
    source = tdem.sources.CircularLoop(
        receiver_list=[receiver],
        location=np.array([0.0, 0.0, height]),
        waveform=tdem.sources.PiecewiseLinearWaveform(waveform[:, 0], waveform[:, 1]),
        radius=radius,
        current=1.0 / area,
    )
    sim = tdem.Simulation1DLayered(
        survey=tdem.Survey([source]),
        thicknesses=np.array(thicknesses),
        sigmaMap=maps.ExpMap(nP=len(sigma)),
    )
    expected = sim.dpred(np.log(sigma))

    loop = regular_polygon(n_vertex, area)
    np.testing.assert_allclose(polygon_area(loop), area, rtol=1e-12)
    ours = AnemoneBackend(
        loop,
        (0.0, 0.0, 0.0),
        [
            dict(
                gate_open=times * 0.99,
                gate_close=times * 1.01,
                waveform=waveform,
                filters=[],
                primary_factor=0.0,
            )
        ],
        reference_height=height,
    )
    response = ours.response(
        np.array([sigma]), np.array(thicknesses), np.array([height])
    )[0]
    early = times < 50e-6
    np.testing.assert_allclose(response[early], expected[early], rtol=1e-3)
    np.testing.assert_allclose(response, expected, rtol=0.03)


def test_a_polygon_stays_a_polygon():
    """19 vertices at one radius are not swapped for the circle through them.

    anemone does that swap from 20 points (19 vertices and the closing one), and the
    circle's area is 1.8 % larger than this polygon's. The backend undoes it, so an
    18-sided and a 19-sided polygon of one area give the same response.
    """
    area = np.pi * 10.0**2  # [m²]
    times = np.logspace(-5, -3, 6)  # [s]
    waveform = np.array([[-1.0e-3, 0.0], [-9.0e-4, 1.0], [0.0, 1.0], [2.5e-6, 0.0]])
    response = {}
    for n_vertex in (18, 19):
        ours = AnemoneBackend(
            regular_polygon(n_vertex, area),
            (0.0, 0.0, 0.0),
            [
                dict(
                    gate_open=times * 0.99,
                    gate_close=times * 1.01,
                    waveform=waveform,
                    filters=[],
                    primary_factor=0.0,
                )
            ],
            reference_height=30.0,
        )
        response[n_vertex] = ours.response(
            np.array([[0.02, 0.02]]), np.array([30.0]), np.array([30.0])
        )
    np.testing.assert_allclose(response[19], response[18], rtol=1e-3)


# ---- precision --------------------------------------------------------------------------
def test_single_precision_modes_stay_close_to_float64(backend):
    """``float32`` and ``mixed`` return float64 arrays within 1e-3 of float64."""
    sigma = conductivities()
    exact = backend.response(sigma, THICKNESSES, HEIGHTS)
    exact_ds = backend.dresponse_dsigma(sigma, THICKNESSES, HEIGHTS)
    for dtype in ("float32", "mixed"):
        ours = make_backend(dtype=dtype)
        response = ours.response(sigma, THICKNESSES, HEIGHTS)
        assert response.dtype == np.float64
        np.testing.assert_allclose(response, exact, rtol=1e-3)
        ds = ours.dresponse_dsigma(sigma, THICKNESSES, HEIGHTS)
        np.testing.assert_allclose(ds, exact_ds, rtol=1e-3, atol=1e-3 * np.abs(exact_ds).max())
    # the calls leave torch's default precision as anemone set it
    assert torch.get_default_dtype() == torch.float64


def test_single_precision_on_resistive_ground(backend):
    """1000 ohm.m, where the signal is weakest: both single-precision modes within 1e-3.

    Measured here: 1.0e-4 for ``float32`` and 1.2e-4 for ``mixed``. The two are alike
    because what single precision loses on this system is lost in the sum over the
    kernel points, which both do in single precision, not in the reflection
    coefficient, which only ``float32`` does.
    """
    sigma = np.full((1, N_LAYER), 1e-3)  # [S/m]
    heights = HEIGHTS[:1]
    exact = backend.response(sigma, THICKNESSES, heights)
    for dtype in ("float32", "mixed"):
        response = make_backend(dtype=dtype).response(sigma, THICKNESSES, heights)
        np.testing.assert_allclose(response, exact, rtol=1e-3)


def test_a_half_cast_backend_refuses_to_run():
    """A float32 backend with a 64-bit tensor left in it stops, naming the tensor."""
    ours = make_backend(dtype="float32")
    ours._lamda = ours._lamda.to(torch.complex128)
    with pytest.raises(RuntimeError, match="dtype is 'float32', but the backend's lambda"):
        ours.response(conductivities(), THICKNESSES, HEIGHTS)


def test_refusals():
    with pytest.raises(ValueError, match="device 'mps' needs dtype 'float32'"):
        make_backend(device="mps", dtype="float64")
    with pytest.raises(ValueError, match="dtype must be"):
        make_backend(dtype="float16")
    with pytest.raises(ValueError, match="device must be"):
        make_backend(device="gpu")
    # a gate that opens before time zero
    channels = make_channels()
    channels[0]["gate_open"] = np.r_[-1e-6, GATE_OPEN[0][1:]]
    with pytest.raises(ValueError, match="Channel 1: every gate must open after time zero"):
        make_backend(channels=channels)
    # one layer: anemone's derivative needs two
    ours = make_backend()
    with pytest.raises(ValueError, match="at least two layers"):
        ours.response(np.array([[0.01]]), np.array([]), np.array([30.0]))


def test_describe_names_the_forward(backend):
    text = backend.describe()
    for part in ("anemone", "torch", "device cpu", "dtype float64", "kernel points"):
        assert part in text


# ---- devices ----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device here")
@pytest.mark.parametrize("dtype", ["float64", "float32", "mixed"])
def test_cuda_gives_the_cpus_results(dtype):
    sigma = conductivities()
    on_cpu = make_backend(dtype=dtype)
    on_gpu = make_backend(dtype=dtype, device="cuda")
    rtol = 1e-10 if dtype == "float64" else 1e-3
    for call in ("response", "dresponse_dheight"):
        np.testing.assert_allclose(
            getattr(on_gpu, call)(sigma, THICKNESSES, HEIGHTS),
            getattr(on_cpu, call)(sigma, THICKNESSES, HEIGHTS),
            rtol=rtol,
        )
    cpu_ds = on_cpu.dresponse_dsigma(sigma, THICKNESSES, HEIGHTS)
    np.testing.assert_allclose(
        on_gpu.dresponse_dsigma(sigma, THICKNESSES, HEIGHTS),
        cpu_ds,
        rtol=rtol,
        atol=rtol * np.abs(cpu_ds).max(),
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Metal device here")
def test_mps_gives_the_cpus_float32_results():
    sigma = conductivities()
    on_cpu = make_backend(dtype="float32")
    on_gpu = make_backend(dtype="float32", device="mps")
    np.testing.assert_allclose(
        on_gpu.response(sigma, THICKNESSES, HEIGHTS),
        on_cpu.response(sigma, THICKNESSES, HEIGHTS),
        rtol=1e-3,
    )
    cpu_ds = on_cpu.dresponse_dsigma(sigma, THICKNESSES, HEIGHTS)
    np.testing.assert_allclose(
        on_gpu.dresponse_dsigma(sigma, THICKNESSES, HEIGHTS),
        cpu_ds,
        rtol=1e-3,
        atol=1e-3 * np.abs(cpu_ds).max(),
    )
