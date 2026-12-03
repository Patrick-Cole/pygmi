pygmi.maggrv.tiltdepth
======================

.. py:module:: pygmi.maggrv.tiltdepth

.. autoapi-nested-parse::

   Tilt Depth Routine.

   Based on work by EH Stettler

   .. rubric:: References

   Salem et al., 2007, Leading Edge, Dec,p1502-5



Classes
-------

.. autoapisummary::

   pygmi.maggrv.tiltdepth.TiltDepth


Functions
---------

.. autoapisummary::

   pygmi.maggrv.tiltdepth.tiltdepth
   pygmi.maggrv.tiltdepth.distpc
   pygmi.maggrv.tiltdepth.vgrad


Module Contents
---------------

.. py:class:: TiltDepth(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Primary class for the Tilt Depth.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: rtp_choice()

      Check if RTP must be done.



   .. py:method:: save_depths()

      Save depths.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: change_cbar()

      Change the colour map for the colour bar.



   .. py:method:: calculate()

      Routine which occurs when apply button is pressed.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: tiltdepth(data, inc = None, dec = None, pbar = None, showlog = print)

   Calculate tilt depth.

   Output is stored in self.outdata.

   :param data: PyGMI raster dataset.
   :param inc: Magnetic inclination, by default None.
   :param dec: Magnetic declination, by default None.
   :param piter: Progress bar iterator. The default is None.
   :param showlog: Display information. The default is print.

   :returns: Resulting depths and coordinates.
   :rtype: :py:class:`GeoDataFrame`


.. py:function:: distpc(dx, dy, dx0, dy0, dcnt)

   Find closest distances.

   :param dx: X array.
   :param dy: Y array.
   :param dx0: X point to measure distance from.
   :param dy0: Y point to measure distance from.
   :param dcnt: Starting index to measure distance from.

   :returns: Index of closest distance found in x and y arrays.
   :rtype: :py:class:`int`


.. py:function:: vgrad(cnt)

   Get contour gradients at vertices.

   :param cnt: Output from Matplotlib's axes.contour.

   :returns: * **gx** (:py:class:`ndarray`) -- X gradients.
             * **gy** (:py:class:`ndarray`) -- Y gradients.
             * **cgrad** (:py:class:`ndarray`) -- Contour gradient.
             * **cntid** (:py:class:`ndarray`) -- Contour index.


