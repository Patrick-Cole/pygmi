pygmi.raster.fft
================

.. py:module:: pygmi.raster.fft

.. autoapi-nested-parse::

   A set of FFT routines.



Functions
---------

.. autoapisummary::

   pygmi.raster.fft.fftprep
   pygmi.raster.fft.fft_getkxy
   pygmi.raster.fft.nextpow2
   pygmi.raster.fft.calculate_raps


Module Contents
---------------

.. py:function:: fftprep(data)

   FFT preparation.

   This routine pads using minimum curvature gridding.

   :param data: Input dataset.

   :returns: * **zfin** (:py:class:`ndarray.`) -- Output prepared data.
             * **datamedian** (:py:class:`float`) -- Median of data.


.. py:function:: fft_getkxy(fftmod, xdim, ydim)

   Get KX and KY.

   :param fftmod: FFT data.
   :param xdim: Cell x dimension.
   :param ydim: Cell y dimension.

   :returns: * **KX** (:py:class:`ndarray`) -- X sample frequencies.
             * **KY** (:py:class:`ndarray`) -- Y sample frequencies.


.. py:function:: nextpow2(n)

   Next power of 2.

   :param n: Current value.

   :returns: Output next power of 2.
   :rtype: :py:class:`float` or :py:class:`numpy array`


.. py:function:: calculate_raps(dat)

   Calculate the Radially Averaged Power Spectrum (RAPS) of a 2D dataset.

   :param dat: Input dataset.

   :returns: * **k** (:py:class:`ndarray`) -- The 1D array of radial wavenumbers.
             * **raps** (:py:class:`ndarray`) -- The 1D array of radially averaged power spectrum values.


