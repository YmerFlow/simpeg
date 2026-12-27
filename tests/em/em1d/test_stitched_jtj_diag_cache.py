"""The stitched simulation's JtJ diagonal is rebuilt when the model changes."""

import numpy as np

import simpeg.electromagnetics.time_domain as tdem
from simpeg import maps

N_SOUNDING = 3
N_LAYER = 5


def make_simulation(fix_Jmatrix=False):
    """Build a small stitched TEM simulation with conductivity as the only model.

    Parameters
    ----------
    fix_Jmatrix : bool
        Passed to the simulation: True keeps the first Jacobian for every later model.

    Returns
    -------
    simpeg.electromagnetics.time_domain.Simulation1DLayeredStitched
        Three soundings 20 m apart, five layers, eight gates from 0.01 ms to 1 ms, the
        transmitter 30 m above flat ground. The model is log conductivity [log(S/m)],
        sounding by sounding.
    """
    thicknesses = 5.0 * 1.5 ** np.arange(N_LAYER - 1)  # layer thicknesses [m]
    times = np.logspace(-5, -3, 8)  # gate times [s]
    waveform = tdem.sources.StepOffWaveform()
    x = 20.0 * np.arange(N_SOUNDING)  # sounding positions along the line [m]

    sources = []
    for i_sounding in range(N_SOUNDING):
        # transmitter 30 m above the ground, receiver behind and 2 m above it
        location = np.r_[x[i_sounding], 0.0, 30.0]
        receiver = tdem.receivers.PointMagneticFluxTimeDerivative(
            location + np.r_[13.25, 0.0, 2.0], times, "z"
        )
        sources.append(
            tdem.sources.MagDipole(
                [receiver],
                location=location,
                waveform=waveform,
                orientation="z",
                i_sounding=i_sounding,
            )
        )

    return tdem.Simulation1DLayeredStitched(
        survey=tdem.Survey(sources),
        thicknesses=thicknesses,
        sigmaMap=maps.ExpMap(nP=N_LAYER * N_SOUNDING),
        topo=np.c_[x, np.zeros(N_SOUNDING), np.zeros(N_SOUNDING)],
        parallel=False,
        n_cpu=1,
        fix_Jmatrix=fix_Jmatrix,
    )


def two_models():
    """Two log-conductivity models [log(S/m)] with clearly different Jacobians."""
    # 100 ohm.m everywhere
    first = np.full(N_LAYER * N_SOUNDING, np.log(1.0 / 100.0))
    # the same, with the first sounding at 5 ohm.m
    second = first.copy()
    second[:N_LAYER] = np.log(1.0 / 5.0)
    return first, second


def diagonal_at(simulation, model):
    """Set the model as an inversion does, by a forward, then read the JtJ diagonal."""
    simulation.dpred(model)
    return simulation.getJtJdiag(model).copy()


def test_jtj_diagonal_follows_the_model():
    first, second = two_models()

    # one simulation taken from the first model to the second, as an inversion does
    simulation = make_simulation()
    diagonal_first = diagonal_at(simulation, first)
    diagonal_second = diagonal_at(simulation, second)

    # a simulation that has only ever seen the second model
    expected = diagonal_at(make_simulation(), second)

    # the control: the two models do have different diagonals
    assert not np.allclose(diagonal_first, expected, rtol=0.1)
    np.testing.assert_allclose(diagonal_second, expected, rtol=1e-12)


def test_jtj_diagonal_is_held_with_a_fixed_jacobian():
    first, second = two_models()

    # fix_Jmatrix keeps the first Jacobian, and its diagonal with it
    simulation = make_simulation(fix_Jmatrix=True)
    diagonal_first = diagonal_at(simulation, first)
    diagonal_second = diagonal_at(simulation, second)

    np.testing.assert_array_equal(diagonal_second, diagonal_first)
