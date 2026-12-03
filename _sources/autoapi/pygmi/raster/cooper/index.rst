pygmi.raster.cooper
===================

.. py:module:: pygmi.raster.cooper

.. autoapi-nested-parse::

   A collection of routines by Gordon Cooper for filtering raster data.

   |    School of Geosciences, University of the Witwatersrand
   |    Johannesburg, South Africa
   |    cooperg@geosciences.wits.ac.za
   |    http://www.wits.ac.za/science/geophysics/gc.htm



Classes
-------

.. autoapisummary::

   pygmi.raster.cooper.Gradients
   pygmi.raster.cooper.Visibility2d
   pygmi.raster.cooper.AGC


Functions
---------

.. autoapisummary::

   pygmi.raster.cooper.gradients
   pygmi.raster.cooper.thgrad
   pygmi.raster.cooper.derivative_ratio
   pygmi.raster.cooper.visibility2d
   pygmi.raster.cooper.visibilitytot
   pygmi.raster.cooper.nextpow2
   pygmi.raster.cooper.agc


Module Contents
---------------

.. py:class:: Gradients(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Class used to gather information via a GUI, for function gradients.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: azi

      Azimuth/filter direction (degrees)

      :type: :py:class:`float`

   .. attribute:: elev

      Elevation (for sunshading, degrees from horizontal)

      :type: :py:class:`float`

   .. attribute:: order

      Order of DR filter - see paper. Try 1 first.

      :type: :py:class:`int`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: radiochange()

      Check radio button state.



.. py:function:: gradients(data, azi, xint, yint)

   Gradients.

   Compute directional derivative of image data. Based on code by Gordon Cooper.

   :param data: input numpy data array
   :param azi: Filter direction (degrees)
   :param xint: X interval/distance.
   :param yint: Y interval/distance.

   :returns: returns directional derivative
   :rtype: :py:class:`float`


.. py:function:: thgrad(data, xint, yint)

   Gradients.

   Compute total horizontal gradient.

   :param data: input numpy data array
   :param xint: X interval/distance.
   :param yint: Y interval/distance.

   :returns: returns total horizontal gradient.
   :rtype: :py:class:`float`


.. py:function:: derivative_ratio(data, azi, order)

   Compute derivative ratio of image data. Based on code by Gordon Cooper.

   :param data: input numpy data array
   :param azi: Filter direction (degrees)
   :param order: Order of DR filter - see paper. Try 1 first.

   :returns: returns derivative ratio
   :rtype: :py:class:`float`


.. py:class:: Visibility2d(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Class used to gather information via a GUI, for function visibility2d.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: wsize

      window size, must be odd

      :type: :py:class:`int`

   .. attribute:: dh

      height of observer above surface

      :type: :py:class:`float`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: visibility2d(idata, wsize, dh, piter = iter)

   Compute visibility as a textural measure.

   Compute vertical derivatives by calculating the visibility at different
   heights above the surface (see paper)

   :param data: input dataset - numpy MxN array
   :param wsize: window size, must be odd
   :param dh: height of observer above surface
   :param piter: Progress bar iterable. The default is iter.

   :returns: * **vtot** (:py:class:`MaskedArray`) -- Total visibility.
             * **vstd** (:py:class:`MaskedArray`) -- Visibility variation.
             * **vsum** (:py:class:`MaskedArray`) -- Visibility vector resultant.


.. py:function:: visibilitytot(data, wsize, dh)

   Compute visibility as a textural measure.

   Compute vertical derivatives by calculating the visibility at different
   heights above the surface (see paper)

   :param data: input dataset - numpy MxN array
   :param wsize: window size, must be odd
   :param dh: height of observer above surface

   :returns: Total visibility.
   :rtype: :py:class:`ndarray`


.. py:function:: nextpow2(n)

   Next power of 2.

   :param n: Current value, can be float or array.

   :returns: Output.
   :rtype: :py:class:`float` or :py:class:`numpy array`


.. py:class:: AGC(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Class used to gather information via a GUI, for function AGC.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: wsize

      window size, must be odd

      :type: :py:class:`int`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: agc(idata, wsize, atype = 'mean', nodata = 0.0, piter = iter)

   AGC for map data, based on code by Gordon Cooper.

   :param idata: Raster data.
   :param wsize: Window size, must be odd.
   :param atype: AGC type - can be median, rms or mean, default is 'mean'.
   :param nodata: no data value, default is 0.
   :param piter: Progress bar iterable. The default is iter.

   :returns: Output AGC data
   :rtype: :py:class:`MaskedArray`


