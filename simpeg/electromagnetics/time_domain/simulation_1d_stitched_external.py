"""Stitched 1D time-domain simulation whose forward comes from an external backend.

The stitched simulation models a set of 1D soundings. simpeg's own class computes each
sounding with ``Simulation1DLayered`` in a pool of worker processes. The class here keeps
everything simpeg's inversion uses from that class (the model mapping, the sparse
Jacobian, ``Jvec``, ``Jtvec``, ``getJtJdiag``, the caching) and hands the two expensive
computations, the response and its derivatives, to a *backend*: an object that evaluates
a whole batch of soundings in one call, for example on a GPU.

A backend is any object with these methods. ``sigma`` is ``(n_sounding, n_layer)``
conductivity [S/m], ``thicknesses`` is ``(n_layer - 1,)`` [m], top down and without the
halfspace, and ``heights`` is ``(n_sounding,)``, the transmitter's height above the
ground [m]:

- ``response(sigma, thicknesses, heights)`` returns ``(n_sounding, n_gate)``, the data in
  the survey's units and sign, float64.
- ``dresponse_dsigma(sigma, thicknesses, heights)`` returns
  ``(n_sounding, n_gate, n_layer)``, the derivative of the data in each layer's
  conductivity [data units per S/m], float64.
- ``dresponse_dheight(sigma, thicknesses, heights)`` returns ``(n_sounding, n_gate)``,
  the derivative of the data in the height [data units per m], float64. Optional: a
  backend without it cannot be used with ``hMap``.
- ``describe()``, optional, returns one line of text about the backend for the log.

The system (loop, receiver, waveforms, gates, filters) belongs to the backend and is
fixed when the backend is built. The heights come with every call, so an inversion that
moves them needs no new backend.
"""

import numpy as np

from .simulation_1d_stitched import Simulation1DLayeredStitched

__all__ = ["Simulation1DLayeredStitchedExternal"]


class Simulation1DLayeredStitchedExternal(Simulation1DLayeredStitched):
    """Stitched 1D TEM simulation with the forward computed by a backend.

    Parameters
    ----------
    backend : object
        The forward, with the methods the module docstring lists. Its gates are the
        data of one sounding, in the survey's order (the sources of a sounding in
        order, each receiver's times in order), restricted to ``data_computed``.
    data_computed : (n_data_per_sounding,) array_like of bool, optional
        Which data of a sounding the backend computes. The others are returned as 0,
        with a zero row in the Jacobian; they must carry no weight in the misfit, which
        is the caller's to ensure. Default: the backend computes every datum.
    **kwargs
        Passed to :class:`Simulation1DLayeredStitched`. ``parallel`` and ``n_cpu`` are
        accepted and not used here: no worker pool is opened, and any threading is the
        backend's own.

    Raises
    ------
    ValueError
        If the soundings do not all have the same number of data, if
        ``data_computed`` has the wrong length, or if ``hMap`` is set and the backend
        has no ``dresponse_dheight``.
    NotImplementedError
        If ``thicknessesMap`` or ``muMap`` is set: the backend interface carries
        conductivity and height only.

    Notes
    -----
    ``forward`` and ``getJ`` are the only methods overridden. ``getJ`` returns the
    stitched class's own format, a list with one dict per sounding: ``"ds"``, the
    ``(n_data, n_layer)`` derivative in conductivity, and with ``hMap`` set ``"dh"``,
    the ``(n_data,)`` derivative in height. So ``getJ_sigma``, ``getJ_height``,
    ``Jvec``, ``Jtvec``, ``getJtJdiag`` and the depth of investigation work unchanged.

    The heights passed to the backend are ``h_vector``: the sources' heights above the
    topography when ``hMap`` is not set, the model's heights when it is.
    """

    def __init__(self, backend=None, data_computed=None, **kwargs):
        if backend is None:
            raise ValueError("Simulation1DLayeredStitchedExternal needs a backend")
        # The stitched base class validates n_cpu as an integer and rejects its own
        # default of None; no pool is opened here, so any valid value will do
        if kwargs.get("n_cpu") is None:
            kwargs["n_cpu"] = 1
        super().__init__(**kwargs)
        self.backend = backend

        # The backend interface has conductivity and height; nothing else can be inverted
        if self.thicknessesMap is not None or self.muMap is not None:
            raise NotImplementedError(
                "An external backend supports sigmaMap and hMap only, not "
                "thicknessesMap or muMap."
            )
        if self.hMap is not None and not hasattr(backend, "dresponse_dheight"):
            raise ValueError(
                "hMap is set, but this backend has no dresponse_dheight: it cannot "
                "give the derivative of the data in the height."
            )

        # Every sounding must have the same data, since the backend returns a block
        n_data = {int(n) for n in self.survey.vnD_by_sounding.values()}
        if len(n_data) != 1:
            raise ValueError(
                "An external backend needs the same number of data in every sounding; "
                "this survey has soundings with %s data." % sorted(n_data)
            )
        self._n_data_per_sounding = n_data.pop()

        if data_computed is None:
            data_computed = np.ones(self._n_data_per_sounding, dtype=bool)
        data_computed = np.asarray(data_computed, dtype=bool)
        if data_computed.shape != (self._n_data_per_sounding,):
            raise ValueError(
                "data_computed must have one entry per datum of a sounding (%d), got "
                "shape %s." % (self._n_data_per_sounding, data_computed.shape)
            )
        self._data_computed = data_computed

        # One line in the log on what computes the forward, since it can be chosen by
        # an environment default rather than by the run's own parameters
        if hasattr(backend, "describe"):
            print("External forward: %s" % backend.describe())

    @property
    def data_computed(self):
        """Which data of a sounding the backend computes.

        Returns
        -------
        (n_data_per_sounding,) numpy.ndarray of bool
        """
        return self._data_computed

    def _backend_args(self):
        """The backend's arguments for the current model.

        Returns
        -------
        sigma : (n_sounding, n_layer) numpy.ndarray
            Conductivity [S/m].
        thicknesses : (n_layer - 1,) numpy.ndarray
            Layer thicknesses [m], top down, without the halfspace.
        heights : (n_sounding,) numpy.ndarray
            Transmitter height above the ground [m].
        """
        # Read sigma through the mapping rather than the cached sigma_matrix: simpeg keeps
        # its caches when a new model is within np.allclose of the last one, and the
        # response should be the given model's, however small the step
        sigma = np.ascontiguousarray(
            np.asarray(self.sigma, dtype=float).reshape((self.n_sounding, self.n_layer))
        )
        thicknesses = np.asarray(self.thicknesses, dtype=float)
        heights = np.asarray(self.h_vector, dtype=float).reshape(-1)
        if heights.shape != (self.n_sounding,):
            raise ValueError(
                "Expected one height per sounding (%d), got %d."
                % (self.n_sounding, heights.size)
            )
        return sigma, thicknesses, heights

    def _full_data(self, values, name, trailing=()):
        """Check a backend result and place it among all the data of each sounding.

        Parameters
        ----------
        values : numpy.ndarray
            ``(n_sounding, n_computed) + trailing``, what the backend returned.
        name : str
            The backend method, for error messages.
        trailing : tuple of int
            Expected shape after the gate axis: ``()`` or ``(n_layer,)``.

        Returns
        -------
        numpy.ndarray
            ``(n_sounding, n_data_per_sounding) + trailing``, float64, with zeros
            where ``data_computed`` is False.

        Raises
        ------
        ValueError
            If the shape is not as expected.
        FloatingPointError
            If any value is not finite. A NaN here would pass silently into the
            misfit and the solver.
        """
        values = np.asarray(values, dtype=float)
        expected = (self.n_sounding, int(self._data_computed.sum())) + tuple(trailing)
        if values.shape != expected:
            raise ValueError(
                "backend.%s returned shape %s, expected %s."
                % (name, values.shape, expected)
            )
        n_bad = int((~np.isfinite(values)).sum())
        if n_bad:
            raise FloatingPointError(
                "backend.%s returned %d non-finite values out of %d."
                % (name, n_bad, values.size)
            )
        if self._data_computed.all():
            return values
        full = np.zeros(
            (self.n_sounding, self._n_data_per_sounding) + tuple(trailing), dtype=float
        )
        full[:, self._data_computed] = values
        return full

    def forward(self, m):
        """Predicted data for a model.

        Parameters
        ----------
        m : (n_param,) numpy.ndarray
            The model, as ``sigmaMap`` (and ``hMap``) read it.

        Returns
        -------
        (n_data,) numpy.ndarray
            The data, sounding by sounding, in the survey's order and units.
        """
        self.model = m
        response = self.backend.response(*self._backend_args())
        return self._full_data(response, "response").reshape(-1)

    def getJ(self, m):
        """Derivatives of the data, one dict per sounding, built once per model.

        Parameters
        ----------
        m : (n_param,) numpy.ndarray
            The model.

        Returns
        -------
        list of dict
            For each sounding ``"ds"``, ``(n_data, n_layer)``, the derivative of its
            data in its layers' conductivity [data units per S/m]; and with ``hMap``
            set ``"dh"``, ``(n_data,)``, the derivative in its height [data units per
            m]. Kept in ``_J`` until the model changes.
        """
        self.model = m
        if getattr(self, "_J", None) is None:
            args = self._backend_args()
            ds = self._full_data(
                self.backend.dresponse_dsigma(*args),
                "dresponse_dsigma",
                trailing=(self.n_layer,),
            )
            J = [{"ds": ds[i]} for i in range(self.n_sounding)]
            if self.hMap is not None:
                dh = self._full_data(
                    self.backend.dresponse_dheight(*args), "dresponse_dheight"
                )
                for i in range(self.n_sounding):
                    J[i]["dh"] = dh[i]
            self._J = J
        return self._J
