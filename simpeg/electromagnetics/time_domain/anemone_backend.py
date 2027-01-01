"""anemone's batched PyTorch 1D TEM forward, as a backend for the stitched simulation.

anemone (https://github.com/hydrogeophysicsgroup/anemone, MIT) computes the response of
a layered earth to a horizontal loop for a whole batch of models in one call, on a CPU
or a GPU, and has an analytic derivative in the layers' conductivity.
:class:`AnemoneBackend` puts it behind the backend interface of
:class:`~simpeg.electromagnetics.time_domain.Simulation1DLayeredStitchedExternal`.

This module imports torch and anemone when it is imported, so nothing imports it unless
the anemone forward was chosen (``simulation__forward = "anemone"``).

What it models
--------------
- The transmitter as the polygon loop given, the receiver at its own position, vertical
  component.
- Each gate as the average over its window, after the waveform and the receiver filters.
- Every sounding at its own height. anemone builds its operator for one height; the
  height enters only as ``exp(-lambda * (h_tx + h_rx))`` at each kernel point, so one
  operator at a reference height ``h0`` gives any height ``h`` exactly by the factor
  ``exp(-2 * lambda * (h - h0))``. That factor's derivative is the derivative of the
  data in the height.

How it uses anemone
-------------------
The setup uses anemone's own pieces (``Forward.setup``, ``make_H2t``). The calls do
anemone's last step here, so the height factor can go in: the reflection coefficient
(``rte``) or its derivative (``drte_dsigma``) at the kernel points, times the height
factor, contracted with the operator. This reads anemone internals (``t2t``, ``geomz``,
``omega1``, ``lamda1``, ``primary``), which is why anemone is pinned by commit and the
tests compare this path with anemone's own ``Forward`` call.
"""

import contextlib
import importlib.metadata
import json
import time

import numpy as np
import torch

import anemone  # noqa: F401  importing it sets torch's default dtype to float64
from anemone import constants as c
from anemone.forwards import Forward
from anemone.physics import drte_dsigma, rte
from anemone.system import (
    ButterworthFilter,
    Loop,
    Receiver,
    Waveform,
    allpole_stepoff_response,
    make_H2t,
)

__all__ = ["AnemoneBackend", "GaussianRLCFilter", "polygon_area"]

#: Soundings per call when none is given. The Jacobian's working arrays grow with
#: layers x soundings x kernel points, so memory, more than speed, sets this.
DEFAULT_BATCH_SIZE = 32

#: anemone's own default for dropping kernel points. For each gate, over a 100 ohm.m
#: halfspace, the smallest terms are dropped until their magnitudes add up to this
#: fraction of all the magnitudes. Where a gate's terms cancel (inside a ramp, or just
#: after one) the response is much smaller than the sum of magnitudes, so its relative
#: error is larger than this number.
DEFAULT_TOLERANCE = 1e-6

#: anemone returns dB/dt positive for a normal decay, as AarhusInv does. simpeg's
#: receivers return the vertical dB/dt itself, which is negative after turn-off.
SIGN = -1.0


class GaussianRLCFilter:
    """A second-order low-pass receiver filter, in anemone's filter interface.

    The filter is ``w0**2 / (s**2 + 2 * z * w0 * s + w0**2)`` with
    ``w0 = 2 * pi * cutoff``, the form simpeg's ``gex_low_pass_response`` uses for a
    GEX filter order between 0 and 1 (a Gaussian-RLC filter with damping ``z``).

    Parameters
    ----------
    fcut : float
        Cutoff frequency [Hz].
    damping : float
        Damping ``z`` [dimensionless], 0 < z < 1: the filter order as the GEX writes it.
    """

    def __init__(self, fcut, damping):
        self.fcut = float(fcut)
        self.damping = float(damping)
        if not 0.0 < self.damping < 1.0:
            raise ValueError(
                "A Gaussian-RLC filter needs a damping between 0 and 1, got %r."
                % damping
            )

    def __call__(self, f):
        """Frequency response at frequencies ``f`` [Hz] (tensor or array), dimensionless."""
        s = 1j * f / self.fcut
        return 1.0 / (s**2 + 2.0 * self.damping * s + 1.0)

    def omega_filter(self, omega):
        """Frequency response at angular frequencies ``omega`` [rad/s]."""
        return self(omega / (2.0 * np.pi))

    def poles(self):
        """The filter's two poles [rad/s], a complex pair in the left half plane."""
        w0 = 2.0 * np.pi * self.fcut
        root = np.sqrt(1.0 - self.damping**2)
        return w0 * np.array([-self.damping + 1j * root, -self.damping - 1j * root])

    def stepoff_response(self, t):
        """Response to a unit step-off at times ``t`` [s]: 1 before 0, decaying after."""
        return allpole_stepoff_response(self.poles(), t)


class _FilterChain:
    """Receiver filters in series, in anemone's filter interface.

    anemone's own ``FilterChain`` is typed for its Butterworth filters; this one takes
    any filter with ``omega_filter`` and ``poles``.
    """

    def __init__(self, filters):
        self.filters = list(filters)

    def omega_filter(self, omega):
        """Product of the filters' responses at angular frequencies ``omega`` [rad/s]."""
        response = self.filters[0].omega_filter(omega)
        for one in self.filters[1:]:
            response = response * one.omega_filter(omega)
        return response

    def stepoff_response(self, t):
        """Step-off response of the chain at times ``t`` [s], from all the poles together."""
        poles = np.concatenate([np.atleast_1d(one.poles()) for one in self.filters])
        return allpole_stepoff_response(poles, t)


def _make_filter(filters):
    """anemone filter for a channel's ``[(order, cutoff_hz), ...]``, or None for no filter.

    The order is read as simpeg reads a GEX filter order: an integer n of 1 or more is
    a Butterworth filter of order n, a value between 0 and 1 a Gaussian-RLC filter with
    that damping.
    """
    chain = []
    for order, cutoff in filters:
        order, cutoff = float(order), float(cutoff)
        if 0.0 < order < 1.0:
            chain.append(GaussianRLCFilter(cutoff, order))
        elif order >= 1.0 and order == int(order):
            if int(order) > 4:
                raise NotImplementedError(
                    "anemone has Butterworth filters of order 1 to 4, got %d."
                    % int(order)
                )
            chain.append(ButterworthFilter(cutoff, int(order)))
        else:
            raise ValueError(
                "A receiver filter order must be between 0 and 1, or a whole number "
                "of 1 or more, got %r." % order
            )
    return _FilterChain(chain) if chain else None


def polygon_area(xy):
    """Area of a polygon by the shoelace formula.

    Parameters
    ----------
    xy : (n_vertex, 2) array_like
        The vertices in order [m]; the polygon is closed from the last to the first.

    Returns
    -------
    float
        The area [m²], positive whichever way round the vertices go.
    """
    xy = np.asarray(xy, dtype=float)
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def anemone_version():
    """anemone's version, with its commit when pip installed it from git."""
    distribution = importlib.metadata.distribution("anemone-core")
    text = distribution.read_text("direct_url.json")
    commit = json.loads(text).get("vcs_info", {}).get("commit_id") if text else None
    if commit:
        return "%s (%s)" % (distribution.version, commit[:7])
    return distribution.version


class AnemoneBackend:
    """anemone's forward for one TEM system, at any transmitter height.

    Parameters
    ----------
    loop_xy : (n_vertex, 2) array_like
        The transmitter loop's vertices in order [m], in the system's own frame. Not
        closed: the last vertex joins the first.
    receiver_position : (3,) array_like
        The receiver in the same frame [m]: x, y, and its height above the loop
        (positive up).
    channels : list of dict
        One per channel, in the data's order. Each has ``gate_open`` and ``gate_close``
        (``(n_gate,)``, the gate windows [s] on the waveform's time axis, every one
        opening after time zero), ``waveform`` (``(n_point, 2)``: time [s] and current
        as a fraction of the peak, piecewise linear between the points and constant
        before the first and after the last), ``filters``
        (``[(order, cutoff_hz), ...]``, read as simpeg reads a GEX filter order; empty
        for none) and ``primary_factor`` (float, the fraction of the primary field
        left in the data: 0 leaves it out, 1 adds all of it).
    reference_height : float
        Transmitter height above the ground the operator is built at [m]. Use the
        lowest height the calls will ask for: every other height is then reached by a
        factor of 1 or less. A call below it builds the operator again, lower.
    device : {"cpu", "cuda", "mps"}
        Where the calls run. The setup always runs on the CPU.
    dtype : {"float64", "float32", "mixed"}
        Precision of the calls. ``float32`` casts the operator and the kernel points to
        single precision. ``mixed`` computes the reflection coefficient and its
        derivative in double precision and contracts them with a single-precision
        operator. The setup is always in double precision, and so is what is returned.
    batch_size : int, optional
        Soundings per call; ``DEFAULT_BATCH_SIZE`` when None or 0.
    n_threads : int, optional
        torch's CPU threads; left as torch has them when None. Used on the CPU only.
    reference_margin : float
        How far below the lowest height asked for a rebuilt operator is placed [m], so
        heights that keep moving down do not rebuild it at every call.
    tolerance : float or None
        anemone's tolerance for dropping kernel points (see ``DEFAULT_TOLERANCE``);
        smaller keeps more points and costs time in proportion. None keeps them all,
        about a quarter of a million, which is for checks, not for inverting.
    moment_area : float, optional
        Area the response is divided by [m²], to give data per unit moment. The
        polygon's own area when None.

    Raises
    ------
    ValueError
        For an unknown device or dtype, ``mps`` with anything but ``float32``, a gate
        that does not open after time zero, or no channels.
    RuntimeError
        If the device is not available to torch here.

    Notes
    -----
    The data are dB/dt of the vertical field per unit transmitter moment [V/(A m⁴)], in
    simpeg's sign (negative for a normal decay), all the gates of the first channel,
    then the second, and so on.

    Reaching another height by the factor ``exp(-2 * lambda * (h - h0))`` is exact for
    the kernel points kept: with ``tolerance=None`` it equals a setup at that height to
    rounding. What it costs with a tolerance is that the points were chosen for the
    reference height, so the error of the dropped ones grows slowly with the height
    above it. The tests measure both.
    """

    def __init__(
        self,
        loop_xy,
        receiver_position,
        channels,
        reference_height,
        device="cpu",
        dtype="float64",
        batch_size=None,
        n_threads=None,
        reference_margin=0.0,
        tolerance=DEFAULT_TOLERANCE,
        moment_area=None,
    ):
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be 'cpu', 'cuda' or 'mps', got %r." % device)
        if dtype not in ("float64", "float32", "mixed"):
            raise ValueError(
                "dtype must be 'float64', 'float32' or 'mixed', got %r." % dtype
            )
        if device == "mps" and dtype != "float32":
            raise ValueError(
                "device 'mps' needs dtype 'float32': Metal has no double precision, "
                "which %r uses." % dtype
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "device is 'cuda', but torch finds no CUDA device here (torch %s)."
                % torch.__version__
            )
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(
                "device is 'mps', but torch finds no Metal device here (torch %s)."
                % torch.__version__
            )
        if not channels:
            raise ValueError("The anemone backend needs at least one channel.")

        self.device = device
        self.dtype = dtype
        self.batch_size = int(batch_size) if batch_size else DEFAULT_BATCH_SIZE
        self.reference_margin = float(reference_margin)
        self._tolerance = tolerance
        self._loop_xy = np.asarray(loop_xy, dtype=float)
        self._receiver_position = np.asarray(receiver_position, dtype=float)

        # Copy the channels as arrays, and refuse gates anemone cannot compute: its
        # gate average is taken in the logarithm of time, so a window must open after 0
        self._channels = []
        for number, channel in enumerate(channels, start=1):
            gate_open = np.asarray(channel["gate_open"], dtype=float)
            gate_close = np.asarray(channel["gate_close"], dtype=float)
            if gate_open.shape != gate_close.shape or gate_open.ndim != 1:
                raise ValueError(
                    "Channel %d: gate_open and gate_close must be 1D and alike."
                    % number
                )
            if np.any(gate_open <= 0) or np.any(gate_close <= gate_open):
                raise ValueError(
                    "Channel %d: every gate must open after time zero and close "
                    "after it opens." % number
                )
            self._channels.append(
                dict(
                    gate_open=gate_open,
                    gate_close=gate_close,
                    waveform=np.asarray(channel["waveform"], dtype=float),
                    filters=list(channel.get("filters", [])),
                    primary_factor=float(channel.get("primary_factor", 0.0)),
                )
            )
        self.n_gate = int(sum(ch["gate_open"].size for ch in self._channels))

        # dB/dt for 1 A in one turn -> per unit moment, in simpeg's sign
        area = polygon_area(self._loop_xy) if moment_area is None else float(moment_area)
        self._data_scale = SIGN / area

        if device == "cpu" and n_threads:
            torch.set_num_threads(int(n_threads))

        self.n_setup = 0  # operator builds so far
        self._setup(float(reference_height))

    # ---- setup ------------------------------------------------------------------------
    def _setup(self, reference_height):
        """Build the operator at ``reference_height`` [m] and place it on the device.

        One anemone ``Forward`` per channel gives that channel's time side (waveform,
        filters, gate windows: ``t2t``); the geometry side (``geomz``) is the same for
        all of them. ``make_H2t`` joins the two and drops the kernel points no gate
        needs, as anemone's own ``Forward.__add__`` does for two moments.
        """
        t0 = time.time()
        # the setup is always double precision on the CPU, whatever the calls use
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            # anemone integrates along consecutive points, so the polygon is closed here
            x = np.append(self._loop_xy[:, 0], self._loop_xy[0, 0])
            y = np.append(self._loop_xy[:, 1], self._loop_xy[0, 1])
            loop = Loop(x, y, np.full(x.shape, reference_height))
            # anemone swaps a polygon of 20 or more points that all lie at one radius
            # for the circle through them, whose area is larger than the polygon's
            # (1.7 % for 20 points). The backend models the polygon it was given, and
            # divides by that polygon's area, so the swap is undone.
            if hasattr(loop, "radius"):
                del loop.radius
            rx = self._receiver_position
            receiver = Receiver(
                float(rx[0]), float(rx[1]), reference_height + float(rx[2])
            )

            forwards = []
            for channel in self._channels:
                waveform = Waveform(
                    torch.as_tensor(channel["waveform"][:, 0], dtype=torch.float64),
                    torch.as_tensor(channel["waveform"][:, 1], dtype=torch.float64),
                )
                forwards.append(
                    Forward(
                        loop,
                        receiver,
                        torch.as_tensor(channel["gate_open"], dtype=torch.float64),
                        waveform=waveform,
                        filterfunc=_make_filter(channel["filters"]),
                        t_end=torch.as_tensor(channel["gate_close"], dtype=torch.float64),
                        tolerance=None,
                        do_setup=False,
                    )
                )

            # One time range for every channel, so they share one set of frequencies
            tmin = min((f.tmin for f in forwards), key=float).clone()
            tmax = max((f.tmax for f in forwards), key=float).clone()
            for forward in forwards:
                forward.tmin, forward.tmax = tmin.clone(), tmax.clone()
                forward.tolerance = None
                forward.setup()

            first = forwards[0]
            # every channel must have come out on the same frequencies, or stacking
            # their time sides row by row would mix different kernel points
            for forward in forwards[1:]:
                if not torch.equal(forward.omega1, first.omega1):
                    raise RuntimeError(
                        "anemone set the channels up on different frequencies; "
                        "their operators cannot be joined."
                    )
            if first.geomz.numel() != first.lamda1.numel():
                raise NotImplementedError(
                    "anemone returned a geometry operator for more than one "
                    "receiver position; the backend takes one."
                )
            H2t, omega, lamda = make_H2t(
                torch.vstack([f.t2t for f in forwards]),
                first.geomz.real,
                first.omega1.real.squeeze(),
                first.lamda1.real.squeeze(),
                tolerance=self._tolerance,
            )
            # the same scalings anemone applies after make_H2t
            H2t = H2t.reshape(self.n_gate, -1).to(torch.complex128) * c.mu0
            omega = omega.to(torch.complex128) * c.sqrt_twopi
            lamda = lamda.to(torch.complex128)
            if all(f.filterfunc is None for f in forwards):
                # without a filter the response is twice the real parts' product,
                # which halves the arithmetic; anemone does the same
                H2t = 2.0 * H2t.real

            # the primary field at each gate, scaled by the fraction left in the data
            primary = torch.cat(
                [
                    f.primary.reshape(-1).to(torch.float64) * channel["primary_factor"]
                    for f, channel in zip(forwards, self._channels)
                ]
            )
        finally:
            torch.set_default_dtype(previous_dtype)

        if H2t.shape[0] != self.n_gate or primary.shape[0] != self.n_gate:
            raise RuntimeError(
                "anemone's operator has %d gates and its primary field %d, expected %d."
                % (H2t.shape[0], primary.shape[0], self.n_gate)
            )

        self.reference_height = float(reference_height)
        self.n_kernel = int(H2t.shape[1])
        self._place(H2t, omega, lamda, primary)
        self.n_setup += 1
        self.setup_seconds = time.time() - t0

    def _place(self, H2t, omega, lamda, primary):
        """Cast the double-precision setup to the calls' precision and move it to the device."""
        single_operator = self.dtype in ("float32", "mixed")
        single_kernel = self.dtype == "float32"
        op_real = torch.float32 if single_operator else torch.float64
        op_complex = torch.complex64 if single_operator else torch.complex128
        kernel_complex = torch.complex64 if single_kernel else torch.complex128

        # transposed, (n_kernel, n_gate), so a contraction is one matrix product
        operator = H2t.to(op_complex if H2t.is_complex() else op_real).T.contiguous()
        self._H2t_T = operator.to(self.device)
        self._primary = primary.to(op_real).to(self.device)
        self._omega = omega.to(kernel_complex).to(self.device)
        self._lamda = lamda.to(kernel_complex).to(self.device)

    def _check_precision(self):
        """Refuse to run if a tensor is not in the precision the dtype setting says.

        A tensor left in double precision would make a ``float32`` run quietly slower
        on a GPU (or fail on Metal), and its timing would not be a float32 timing.
        """
        single_operator = self.dtype in ("float32", "mixed")
        single_kernel = self.dtype == "float32"
        wanted = {
            "operator": (self._H2t_T, single_operator),
            "primary field": (self._primary, single_operator),
            "omega": (self._omega, single_kernel),
            "lambda": (self._lamda, single_kernel),
        }
        single = (torch.float32, torch.complex64)
        for name, (tensor, want_single) in wanted.items():
            if (tensor.dtype in single) != want_single:
                raise RuntimeError(
                    "dtype is %r, but the backend's %s is %s."
                    % (self.dtype, name, tensor.dtype)
                )

    # ---- calls ------------------------------------------------------------------------
    def _check_heights(self, heights):
        """Rebuild the operator lower if a height is below the reference height."""
        if not np.all(np.isfinite(heights)) or np.any(heights <= 0):
            raise ValueError("Transmitter heights must be finite and above 0 m.")
        lowest = float(heights.min())
        if lowest < self.reference_height:
            new_reference = lowest - self.reference_margin
            print(
                "anemone forward: a height of %.2f m is below the reference height "
                "%.2f m; building the operator again at %.2f m."
                % (lowest, self.reference_height, new_reference)
            )
            self._setup(new_reference)

    def _chunk_tensors(self, sigma, thicknesses, heights):
        """One chunk's inputs as tensors, shaped for anemone's layer recursion.

        The shapes are the ones anemone's own ``Forward`` gives its models: layers
        first, then models, then two axes of length 1 that the kernel points
        broadcast against.

        Returns
        -------
        sigma : (n_layer, n_model, 1, 1) tensor
            Conductivity [S/m].
        thicknesses : (n_layer - 1, 1, 1, 1) complex tensor
            Layer thicknesses [m].
        factor : (n_model, n_kernel) tensor
            ``exp(-2 * lambda * (h - h0))``, the height factor at each kernel point.
        """
        kernel_real = torch.float32 if self.dtype == "float32" else torch.float64
        kernel_complex = self._omega.dtype
        sigma_t = torch.as_tensor(
            np.ascontiguousarray(sigma.T), dtype=kernel_real, device=self.device
        )[:, :, None, None]
        thick_t = torch.as_tensor(
            thicknesses, dtype=kernel_real, device=self.device
        ).to(kernel_complex)[:, None, None, None]
        # height above the reference [m]: the transmitter and the receiver both move
        # by it, hence the factor 2
        dh = torch.as_tensor(
            heights - self.reference_height, dtype=kernel_real, device=self.device
        )
        factor = torch.exp(-2.0 * self._lamda.real[None, :] * dh[:, None])
        return sigma_t, thick_t, factor

    def _contract(self, kernel):
        """Contract values at the kernel points, ``(..., n_kernel)``, with the operator.

        Returns ``(..., n_gate)`` real: the sum over the kernel points, which holds the
        Hankel and Fourier transforms, the waveform, the filters and the gate windows.
        """
        if self._H2t_T.is_complex():
            return (kernel.to(self._H2t_T.dtype) @ self._H2t_T).real
        return kernel.real.to(self._H2t_T.dtype) @ self._H2t_T

    def _response_chunk(self, sigma, thicknesses, heights):
        """``(n_model, n_gate)`` response of one chunk, anemone's units and sign."""
        sigma_t, thick_t, factor = self._chunk_tensors(sigma, thicknesses, heights)
        n_model = sigma.shape[0]
        reflection = rte(sigma_t, thick_t, self._omega, self._lamda)
        reflection = reflection.reshape(n_model, self.n_kernel) * factor
        return self._contract(reflection) + self._primary

    def _dsigma_chunk(self, sigma, thicknesses, heights):
        """``(n_model, n_gate, n_layer)`` derivative in conductivity of one chunk."""
        sigma_t, thick_t, factor = self._chunk_tensors(sigma, thicknesses, heights)
        n_model, n_layer = sigma.shape
        derivative = drte_dsigma(sigma_t, thick_t, self._omega, self._lamda)
        derivative = derivative.reshape(n_layer, n_model, self.n_kernel) * factor
        # (n_layer, n_model, n_gate) -> (n_model, n_gate, n_layer)
        return self._contract(derivative).permute(1, 2, 0)

    def _dheight_chunk(self, sigma, thicknesses, heights):
        """``(n_model, n_gate)`` derivative in height of one chunk.

        The height is only in the factor ``exp(-2 * lambda * (h - h0))``, whose
        derivative is ``-2 * lambda`` times itself. The primary field does not change
        with height: the loop and the receiver move together.
        """
        sigma_t, thick_t, factor = self._chunk_tensors(sigma, thicknesses, heights)
        n_model = sigma.shape[0]
        reflection = rte(sigma_t, thick_t, self._omega, self._lamda)
        reflection = reflection.reshape(n_model, self.n_kernel)
        return self._contract(reflection * factor * (-2.0 * self._lamda.real))

    def _run(self, chunk_function, sigma, thicknesses, heights):
        """Check the inputs, run ``chunk_function`` over the soundings in chunks, scale.

        Returns a float64 numpy array, soundings on the first axis, in the data's
        units and sign.
        """
        # copies: simpeg hands over read-only arrays, which torch will not wrap quietly
        sigma = np.array(sigma, dtype=float)
        thicknesses = np.array(thicknesses, dtype=float).reshape(-1)
        heights = np.array(heights, dtype=float).reshape(-1)
        if sigma.ndim != 2 or sigma.shape[0] != heights.size:
            raise ValueError(
                "sigma must be (n_sounding, n_layer) with one height per sounding; "
                "got sigma %s and %d heights." % (sigma.shape, heights.size)
            )
        if sigma.shape[1] < 2 or thicknesses.size != sigma.shape[1] - 1:
            raise ValueError(
                "The anemone backend needs at least two layers and n_layer - 1 "
                "thicknesses; got %d layers and %d thicknesses."
                % (sigma.shape[1], thicknesses.size)
            )
        self._check_heights(heights)
        self._check_precision()

        # anemone reads torch's default dtype in places, so a float32 call runs with
        # it set to float32, and it is put back afterwards
        previous_dtype = torch.get_default_dtype()
        if self.dtype == "float32":
            torch.set_default_dtype(torch.float32)
        chunks = []
        try:
            with torch.no_grad():
                for start in range(0, sigma.shape[0], self.batch_size):
                    stop = start + self.batch_size
                    chunk = chunk_function(
                        sigma[start:stop], thicknesses, heights[start:stop]
                    )
                    # to the CPU first, then to double: Metal cannot make a double
                    chunks.append(chunk.cpu().to(torch.float64).numpy())
        finally:
            torch.set_default_dtype(previous_dtype)
        return np.concatenate(chunks, axis=0) * self._data_scale

    def response(self, sigma, thicknesses, heights):
        """The data of every sounding.

        Parameters
        ----------
        sigma : (n_sounding, n_layer) numpy.ndarray
            Conductivity [S/m].
        thicknesses : (n_layer - 1,) numpy.ndarray
            Layer thicknesses [m], top down, without the halfspace.
        heights : (n_sounding,) numpy.ndarray
            Transmitter height above the ground [m].

        Returns
        -------
        (n_sounding, n_gate) numpy.ndarray
            dB/dt per unit moment [V/(A m⁴)], simpeg's sign, float64.
        """
        return self._run(self._response_chunk, sigma, thicknesses, heights)

    def dresponse_dsigma(self, sigma, thicknesses, heights):
        """Derivative of the data in each layer's conductivity.

        Parameters as :meth:`response`.

        Returns
        -------
        (n_sounding, n_gate, n_layer) numpy.ndarray
            [V/(A m⁴) per S/m], float64.
        """
        return self._run(self._dsigma_chunk, sigma, thicknesses, heights)

    def dresponse_dheight(self, sigma, thicknesses, heights):
        """Derivative of the data in the transmitter height.

        Parameters as :meth:`response`.

        Returns
        -------
        (n_sounding, n_gate) numpy.ndarray
            [V/(A m⁴) per m], float64.
        """
        return self._run(self._dheight_chunk, sigma, thicknesses, heights)

    def describe(self):
        """One line for the run's log: what computes the forward, and how."""
        return (
            "anemone %s, torch %s, device %s, dtype %s, %d soundings per call; "
            "%d gates, %d kernel points, reference height %.2f m, set up in %.1f s"
            % (
                anemone_version(),
                torch.__version__,
                self.device,
                self.dtype,
                self.batch_size,
                self.n_gate,
                self.n_kernel,
                self.reference_height,
                self.setup_seconds,
            )
        )
