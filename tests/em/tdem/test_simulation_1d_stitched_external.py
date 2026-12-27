"""Tests of the stitched simulation with an external backend.

These need neither torch nor anemone: the simulation class is driven by a small analytic
backend whose derivatives are known exactly. They check what the class adds to simpeg's
stitched simulation: the data order, the padding of data a backend does not compute, the
Jacobian's format, the cache, and the height derivative with ``hMap``.

The anemone backend's own tests are in ``test_anemone_backend.py``.
"""

import numpy as np
import pytest

import simpeg.electromagnetics.time_domain as tdem
from simpeg import maps, tests

N_LAYER = 6
N_SOUNDING = 3
HEIGHTS = np.array([30.0, 45.0, 60.0])  # transmitter height above the ground [m]
TIMES = [np.logspace(-5, -4, 5), np.logspace(-4.5, -3, 7)]  # gate centers per channel [s]
N_DATA = sum(len(t) for t in TIMES)  # data per sounding


class ToyBackend:
    """An analytic stand-in for a forward, smooth in conductivity and in height.

    ``response[s, g] = exp(-decay[g] * height[s]) * sum_l weights[g, l] * sigma[s, l]**2``,
    so both derivatives are known in closed form. It counts its calls, for the cache
    test.
    """

    def __init__(self, n_gate, n_layer=N_LAYER, seed=0):
        rng = np.random.default_rng(seed)
        self.weights = rng.uniform(0.5, 1.5, (n_gate, n_layer))
        self.decay = rng.uniform(0.01, 0.03, n_gate)  # [1/m]
        self.calls = dict(response=0, dresponse_dsigma=0, dresponse_dheight=0)

    def _attenuation(self, heights):
        """``(n_sounding, n_gate)`` factor exp(-decay * height)."""
        return np.exp(-np.outer(heights, self.decay))

    def response(self, sigma, thicknesses, heights):
        self.calls["response"] += 1
        return self._attenuation(heights) * (sigma**2 @ self.weights.T)

    def dresponse_dsigma(self, sigma, thicknesses, heights):
        self.calls["dresponse_dsigma"] += 1
        return (
            self._attenuation(heights)[:, :, None]
            * 2
            * self.weights[None, :, :]
            * sigma[:, None, :]
        )

    def dresponse_dheight(self, sigma, thicknesses, heights):
        self.calls["dresponse_dheight"] += 1
        return (
            -self.decay[None, :]
            * self._attenuation(heights)
            * (sigma**2 @ self.weights.T)
        )

    def describe(self):
        return "toy backend"


class ToyBackendWithoutHeight:
    """The toy backend with no height derivative, as a backend may be."""

    def __init__(self, n_gate):
        self._toy = ToyBackend(n_gate)
        self.response = self._toy.response
        self.dresponse_dsigma = self._toy.dresponse_dsigma


def make_survey(times_by_sounding=None):
    """A survey of ``N_SOUNDING`` soundings, one source per channel, at ``HEIGHTS``.

    Parameters
    ----------
    times_by_sounding : list of list of numpy.ndarray, optional
        Gate times [s] per sounding and channel; default ``TIMES`` for every sounding.

    Returns
    -------
    simpeg.electromagnetics.time_domain.Survey
    """
    waveform = tdem.sources.StepOffWaveform()
    sources = []
    for i in range(N_SOUNDING):
        times = TIMES if times_by_sounding is None else times_by_sounding[i]
        location = np.array([20.0 * i, 0.0, HEIGHTS[i]])
        receiver_location = location + np.array([13.25, 0.0, 2.0])
        for channel_times in times:
            receiver = tdem.receivers.PointMagneticFluxTimeDerivative(
                receiver_location, channel_times, "z"
            )
            sources.append(
                tdem.sources.MagDipole(
                    [receiver],
                    location=location,
                    waveform=waveform,
                    orientation="z",
                    i_sounding=i,
                )
            )
    return tdem.Survey(sources)


def make_simulation(backend, data_computed=None, invert_height=False):
    """The external simulation on the test survey.

    Parameters
    ----------
    backend : object
        The backend.
    data_computed : array_like of bool, optional
        Passed to the simulation.
    invert_height : bool
        With True the model is ln(conductivity) followed by ln(height), split by a
        wires map, and ``hMap`` is set.

    Returns
    -------
    Simulation1DLayeredStitchedExternal
    """
    thicknesses = 2.0 * 1.3 ** np.arange(N_LAYER - 1)  # [m]
    n_sigma = N_LAYER * N_SOUNDING
    kwargs = dict(
        survey=make_survey(),
        thicknesses=thicknesses,
        backend=backend,
        data_computed=data_computed,
    )
    if invert_height:
        wires = maps.Wires(("sigma", n_sigma), ("h", N_SOUNDING))
        kwargs["sigmaMap"] = maps.ExpMap(nP=n_sigma) * wires.sigma
        kwargs["hMap"] = maps.ExpMap(nP=N_SOUNDING) * wires.h
    else:
        kwargs["sigmaMap"] = maps.ExpMap(nP=n_sigma)
    return tdem.Simulation1DLayeredStitchedExternal(**kwargs)


def start_model(invert_height=False, seed=1):
    """A model of ln(conductivity), sounding-major, and optionally ln(height)."""
    rng = np.random.default_rng(seed)
    m = np.log(rng.uniform(0.005, 0.2, N_LAYER * N_SOUNDING))  # ln [S/m]
    if invert_height:
        m = np.r_[m, np.log(HEIGHTS * 1.1)]  # ln [m]
    return m


def test_data_order_and_heights():
    """The data are sounding-major and each sounding gets its own height and model."""
    backend = ToyBackend(N_DATA)
    sim = make_simulation(backend)
    m = start_model()
    data = sim.dpred(m).reshape(N_SOUNDING, N_DATA)
    sigma = np.exp(m).reshape(N_SOUNDING, N_LAYER)
    for i in range(N_SOUNDING):
        # one sounding alone, at its own height, straight from the backend
        alone = ToyBackend(N_DATA).response(sigma[i : i + 1], None, HEIGHTS[i : i + 1])
        np.testing.assert_allclose(data[i], alone[0], rtol=1e-14)


def test_padding_of_data_not_computed():
    """Data the backend does not compute are 0, with zero rows in the Jacobian."""
    computed = np.ones(N_DATA, dtype=bool)
    computed[:2] = False  # the first two gates of the first channel
    backend = ToyBackend(int(computed.sum()))
    sim = make_simulation(backend, data_computed=computed)
    m = start_model()

    data = sim.dpred(m).reshape(N_SOUNDING, N_DATA)
    assert np.all(data[:, :2] == 0)
    sigma = np.exp(m).reshape(N_SOUNDING, N_LAYER)
    expected = ToyBackend(int(computed.sum())).response(sigma, None, HEIGHTS)
    np.testing.assert_allclose(data[:, 2:], expected, rtol=1e-14)

    J = sim.getJ(m)
    assert len(J) == N_SOUNDING
    for Ji in J:
        assert Ji["ds"].shape == (N_DATA, N_LAYER)
        assert np.all(Ji["ds"][:2] == 0)
        assert "dh" not in Ji


def test_getJ_against_finite_differences():
    """``getJ`` is d(data)/d(sigma), layer by layer, by central differences."""
    backend = ToyBackend(N_DATA)
    sim = make_simulation(backend)
    m = start_model()
    J = sim.getJ(m)
    sigma = np.exp(m)
    for i in range(N_SOUNDING):
        for layer in range(N_LAYER):
            index = i * N_LAYER + layer
            # the toy response is quadratic in sigma, so central differences are exact
            step = 1e-3 * sigma[index]  # [S/m]
            up, down = sigma.copy(), sigma.copy()
            up[index] += step
            down[index] -= step
            diff = (sim.dpred(np.log(up)) - sim.dpred(np.log(down))) / (2 * step)
            diff = diff.reshape(N_SOUNDING, N_DATA)
            np.testing.assert_allclose(J[i]["ds"][:, layer], diff[i], rtol=1e-9)
            # a layer of one sounding does not move another sounding's data
            others = np.delete(diff, i, axis=0)
            assert np.all(others == 0)


@pytest.mark.parametrize("invert_height", [False, True])
def test_derivative_and_adjoint(invert_height):
    """simpeg's derivative test through the maps, and the adjoint test."""
    sim = make_simulation(ToyBackend(N_DATA), invert_height=invert_height)
    m = start_model(invert_height)

    def function_and_derivative(model):
        return sim.dpred(model), lambda v: sim.Jvec(model, v)

    rng = np.random.default_rng(3)
    assert tests.check_derivative(
        function_and_derivative,
        m,
        num=4,
        dx=0.3 * rng.standard_normal(m.size),
        plotIt=False,
        random_seed=5,
    )

    v = rng.standard_normal(m.size)
    w = rng.standard_normal(sim.survey.nD)
    np.testing.assert_allclose(
        w @ sim.Jvec(m, v), v @ sim.Jtvec(m, w), rtol=1e-10
    )


def test_height_derivative_against_finite_differences():
    """With ``hMap``, ``"dh"`` is d(data)/d(height) of each sounding."""
    sim = make_simulation(ToyBackend(N_DATA), invert_height=True)
    m = start_model(invert_height=True)
    J = sim.getJ(m)
    n_sigma = N_LAYER * N_SOUNDING
    for i in range(N_SOUNDING):
        assert J[i]["dh"].shape == (N_DATA,)
        height = np.exp(m[n_sigma + i])  # [m]
        step = 1e-3 * height
        up, down = m.copy(), m.copy()
        up[n_sigma + i] = np.log(height + step)
        down[n_sigma + i] = np.log(height - step)
        diff = (sim.dpred(up) - sim.dpred(down)) / (2 * step)
        np.testing.assert_allclose(
            J[i]["dh"], diff.reshape(N_SOUNDING, N_DATA)[i], rtol=1e-5
        )


def test_jacobian_is_built_once_per_model():
    """``getJ`` calls the backend once, until the model changes.

    The new model is set through ``dpred``, as an inversion does: simpeg's ``Jvec``
    and ``Jtvec`` use the Jacobian of the model last set.
    """
    backend = ToyBackend(N_DATA)
    sim = make_simulation(backend)
    m = start_model()
    v = np.ones(m.size)
    sim.dpred(m)
    sim.Jvec(m, v)
    sim.Jtvec(m, np.ones(sim.survey.nD))
    sim.getJ(m)
    assert backend.calls["dresponse_dsigma"] == 1
    assert backend.calls["dresponse_dheight"] == 0  # no hMap, so never asked for
    sim.dpred(m + 0.1)
    sim.Jvec(m + 0.1, v)
    assert backend.calls["dresponse_dsigma"] == 2


def test_refusals():
    """The class stops with a message where it cannot give a right answer."""
    # no backend
    with pytest.raises(ValueError, match="needs a backend"):
        make_simulation(None)

    # hMap with a backend that has no height derivative
    with pytest.raises(ValueError, match="dresponse_dheight"):
        make_simulation(ToyBackendWithoutHeight(N_DATA), invert_height=True)

    # data_computed of the wrong length
    with pytest.raises(ValueError, match="data_computed"):
        make_simulation(ToyBackend(N_DATA), data_computed=np.ones(N_DATA + 1, bool))

    # a backend that returns the wrong number of gates
    sim = make_simulation(ToyBackend(N_DATA - 1))
    with pytest.raises(ValueError, match="returned shape"):
        sim.dpred(start_model())

    # a backend that returns a NaN
    backend = ToyBackend(N_DATA)
    backend.weights[0, 0] = np.nan
    sim = make_simulation(backend)
    with pytest.raises(FloatingPointError, match="non-finite"):
        sim.dpred(start_model())

    # soundings with different numbers of data
    uneven = [TIMES, TIMES, [TIMES[0], TIMES[1][:-1]]]
    with pytest.raises(ValueError, match="same number of data"):
        tdem.Simulation1DLayeredStitchedExternal(
            survey=make_survey(uneven),
            thicknesses=np.ones(N_LAYER - 1),
            sigmaMap=maps.ExpMap(nP=N_LAYER * N_SOUNDING),
            backend=ToyBackend(N_DATA),
        )
