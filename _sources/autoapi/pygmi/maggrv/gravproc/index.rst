pygmi.maggrv.gravproc
=====================

.. py:module:: pygmi.maggrv.gravproc

.. autoapi-nested-parse::

   A set of data processing routines for gravity.



Classes
-------

.. autoapisummary::

   pygmi.maggrv.gravproc.PlotDrift
   pygmi.maggrv.gravproc.ProcessData


Functions
---------

.. autoapisummary::

   pygmi.maggrv.gravproc.gravcor
   pygmi.maggrv.gravproc.geocentric_radius
   pygmi.maggrv.gravproc.theoretical_gravity
   pygmi.maggrv.gravproc.atmospheric_correction
   pygmi.maggrv.gravproc.height_correction
   pygmi.maggrv.gravproc.spherical_bouguer
   pygmi.maggrv.gravproc.time_convert


Module Contents
---------------

.. py:class:: PlotDrift(parent=None, data = None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Raster Class.

   :param parent: Reference to the parent routine. The default is None.
   :param data: Data to plot. The default is None.


   .. py:method:: update_raster(drift)

      Update the raster plot.

      :param drift: Dictionary containing information for drift plots.



.. py:class:: ProcessData(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Process Gravity Data.

   This class processes gravity data.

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



   .. py:method:: acceptall(nodialog = False)

      Accept option.

      Updates self.outdata, which is used as input to other modules.

      :param nodialog: Run settings without a dialog. The default is False.



   .. py:method:: calcbase()

      Calculate local base station value.

      Ties in the local base station to a known absolute base station.





.. py:function:: gravcor(pdat, basethres, kstat = '', absbase = 978032.67715, dens = 2670, showlog = print)

   Gravity corrections.

   :param pdat: Gravity data.
   :param basethres: Threshold for base station numbers.
   :param kstat: Known base station number, by default 'None'
   :param absbase: Known base station absolute gravity, by default 978032.67715
   :param dens: Background Density (kg/m3), by default 2670
   :param showlog: Display information. The default is print.

   :returns: * **pdat** (:py:class:`DataFrame`) -- Gravity data.
             * **drift** (:py:class:`dict`) -- Dictionary containing information for drift plots.


.. py:function:: geocentric_radius(lat)

   Geocentric radius calculation.

   Calculate the distance from the Earth's center to a point on the spheroid
   surface at a specified geodetic latitude.

   :param lat: Latitude in radians

   :returns: Array of radii.
   :rtype: :py:class:`ndarray`


.. py:function:: theoretical_gravity(lat)

   Calculate the theoretical gravity.

   :param lat: Latitude in radians.

   :returns: Array of theoretical gravity values.
   :rtype: :py:class:`ndarray`


.. py:function:: atmospheric_correction(h)

   Calculate the atmospheric correction.

   :param h: Heights relative to ellipsoid (GPS heights).

   :returns: Atmospheric correction
   :rtype: :py:class:`ndarray`


.. py:function:: height_correction(lat, h)

   Calculate height correction.

   :param lat: Latitude in radians.
   :param h: Heights relative to ellipsoid (GPS heights).

   :returns: Height corrections
   :rtype: :py:class:`ndarray`


.. py:function:: spherical_bouguer(h, dens)

   Calculate spherical Bouguer.

   :param h: Heights relative to ellipsoid (GPS heights).
   :param dens: Density.

   :returns: Spherical Bouguer correction.
   :rtype: :py:class:`ndarray`


.. py:function:: time_convert(x)

   Convert hh:mm:ss to seconds.

   :param x: Time in hh:mm:ss.

   :returns: Time in seconds.
   :rtype: :py:class:`float`


