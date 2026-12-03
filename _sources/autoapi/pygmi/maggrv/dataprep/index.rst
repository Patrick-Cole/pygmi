pygmi.maggrv.dataprep
=====================

.. py:module:: pygmi.maggrv.dataprep

.. autoapi-nested-parse::

   A set of Magnetic Data routines.



Classes
-------

.. autoapisummary::

   pygmi.maggrv.dataprep.ASig
   pygmi.maggrv.dataprep.Continuation
   pygmi.maggrv.dataprep.Tilt1
   pygmi.maggrv.dataprep.RTP


Functions
---------

.. autoapisummary::

   pygmi.maggrv.dataprep.asig
   pygmi.maggrv.dataprep.fftcont
   pygmi.maggrv.dataprep.taylorcont
   pygmi.maggrv.dataprep.tilt1
   pygmi.maggrv.dataprep.nextpow2
   pygmi.maggrv.dataprep.rtp
   pygmi.maggrv.dataprep.mlv_filter


Module Contents
---------------

.. py:class:: ASig(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Calculate analytic signal via a GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: asig(data1, showlog = print, piter = iter)

   Tilt angle calculations.

   Based on work by Gordon Cooper (School of Geosciences, University of the
                                   Witwatersrand, Johannesburg, South Africa)

   :param data1: PyGMI data with matrix of double to be filtered.
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: Analytic signal
   :rtype: :py:class:`MaskedArray`


.. py:class:: Continuation(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to perform upward and downward continuation on potential field data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




.. py:function:: fftcont(data, h, showlog = print, piter = iter)

   Continuation.

   :param data: PyGMI raster data.
   :param h: Height.
   :param showlog: Function for printing text. The default is print.
   :param piter: Progress bar iterable. The default is iter.

   :returns: PyGMI raster data.
   :rtype: :py:class:`Data`


.. py:function:: taylorcont(data, h, showlog = print, piter = iter)

   Taylor Continuation.

   :param data: PyGMI raster data.
   :param h: Height.
   :param showlog: Function for printing text. The default is print.
   :param piter: Progress bar iterable. The default is iter.

   :returns: PyGMI raster data.
   :rtype: :py:class:`Data`


.. py:class:: Tilt1(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Class used to gather information via a GUI, for function tilt1.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: tilt1(data1, azi, s, k = 2, showlog = print, piter = iter)

   Tilt angle calculations.

   Based on work by Gordon Cooper (School of Geosciences, University of the
                                   Witwatersrand, Johannesburg, South Africa)

   :param data1: data with matrix of double to be filtered
   :param azi: directional filter azimuth in degrees from East
   :param s: size of smoothing matrix to use - must be odd input 0 for no smoothing
   :param k: Factor for EHGA filter. Must be > 0. Optional.
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: * **t1** (:py:class:`MaskedArray`) -- Standard tilt angle
             * **th** (:py:class:`MaskedArray`) -- Hyperbolic tilt angle
             * **t2** (:py:class:`MaskedArray`) -- Second order tilt angle
             * **ta** (:py:class:`MaskedArray`) -- Tilt Based Directional Derivative
             * **tdx** (:py:class:`MaskedArray`) -- Total Derivative
             * **tahg** (:py:class:`MaskedArray`) -- Tilt Angle of the Horizontal Gradient
             * **ehga** (:py:class:`MaskedArray`) -- Enhanced Horizontal Gradient Amplitude


.. py:function:: nextpow2(n)

   Next power of 2.

   Based on work by Gordon Cooper (School of Geosciences, University of the
                                   Witwatersrand, Johannesburg, South Africa).

   :param n: Current value.

   :returns: Next power of 2 output.
   :rtype: :py:class:`float` or :py:class:`ndarray`


.. py:class:: RTP(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Perform Reduction to the Pole on Magnetic data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




.. py:function:: rtp(data, I_deg, D_deg, Ia = 20, showlog = print, piter = iter)

   Reduction to the pole.

   :param data: PyGMI raster data.
   :param I_deg: Magnetic inclination.
   :param D_deg: Magnetic declination.
   :param Ia: Amplitude correction inclination Ia in degree. The default is 20.
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: PyGMI raster data.
   :rtype: :py:class:`Data`


.. py:function:: mlv_filter(image, win_size = 5)

   Apply a 2D Mean of Least Variance (MLV) Edge Preserving Filter.

   :param image: 2D grayscale input image (float32 or float64).
   :param win_size: Size of the square window (must be an odd integer), by default 5

   :returns: Filtered 2D image.
   :rtype: :py:class:`ndarray`


