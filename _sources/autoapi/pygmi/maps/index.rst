pygmi.maps
==========

.. py:module:: pygmi.maps

.. autoapi-nested-parse::

   A collection of functions for maps.



Classes
-------

.. autoapisummary::

   pygmi.maps.CustomToolbar
   pygmi.maps.CanvasModule
   pygmi.maps.MapSettings


Functions
---------

.. autoapisummary::

   pygmi.maps.dd2txt
   pygmi.maps.discrete_colorbar
   pygmi.maps.get_neat_intervals
   pygmi.maps.set_axes
   pygmi.maps.xlabels_dd
   pygmi.maps.xlabels_m
   pygmi.maps.ylabels_dd
   pygmi.maps.ylabels_m
   pygmi.maps.set_northscale
   pygmi.maps.set_north
   pygmi.maps.set_scale
   pygmi.maps.tick_formatter


Module Contents
---------------

.. py:class:: CustomToolbar(canvas, parent)

   Bases: :py:obj:`matplotlib.backends.backend_qt.NavigationToolbar2QT`


   Custom toolbar.


   .. py:method:: add_map_btn(update, crs)

      Add map button.

      :param update: Function which will update the map.
      :param crs: PyProj crs of data



   .. py:method:: change_map()

      Refresh plot.



.. py:class:: CanvasModule(parent=None)

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Canvas Module.


   .. py:method:: resizeEvent(event)

      Override Qt's default resize event to suppress immediate rendering.

      :param event: Event variable, used to estimate size.



   .. py:method:: set_map_axes(axes, crs)

      Set the map axes and north arrow.

      :param axes: Primary Matplotlib axes.
      :param crs: PyProj crs of data.



.. py:class:: MapSettings(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Data Layer Stack GUI.

   This class merges datasets which have different rows and columns. It
   resamples them so that they have the same rows and columns.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: dd2txt(dd, islon = True)

   Divides a decimal degree range into neat minute/degree intervals.

   :param start_dd: Minimum coordinate in decimal degrees.
   :param end_dd: Maximum coordinate in decimal degrees.
   :param num_intervals: Number of intervals
   :param islon: Coordinates are longitudes, by default True

   :returns: * **intervals** (:py:class:`ndarray`) -- Tick coordinates.
             * **txt** (:py:class:`list` of :py:class:`str`) -- List of coordinates in degrees and minutes.


.. py:function:: discrete_colorbar(axes, csp, cdat, lbls = None)

   Plot colour bar using discrete colours for a small range of values.

   :param axes: Current axes.
   :param csp: Handle to Matplotlib plotting routine.
   :param cdat: Array of values.
   :param lbls: y tick labels, by default None


.. py:function:: get_neat_intervals(start_dd, end_dd, num_intervals, islon = True)

   Divides a decimal degree range into neat minute/degree intervals.

   :param start_dd: Minimum coordinate in decimal degrees.
   :param end_dd: Maximum coordinate in decimal degrees.
   :param num_intervals: Maximum number of intervals
   :param islon: Coordinates are longitudes, by default True

   :returns: * **intervals** (:py:class:`ndarray`) -- Tick coordinates.
             * **txt** (:py:class:`list` of :py:class:`str`) -- List of coordinates in degrees and minutes.


.. py:function:: set_axes(ax, crs, showdegrees = True, showmetres = True, xticks = 10, yticks = 10)

   Set the axes.

   :param ax: Primary Matplotlib axes.
   :param crs: PyProj crs of data.
   :param showdegrees: Show degrees on the map border.
   :param showmetres: Show metres on the map border.
   :param xticks: Maximum number of x-ticks, by default 10.
   :param yticks: Maximum number of y-ticks, by default 10.


.. py:function:: xlabels_dd(ax, crs, y, pad=15, num=10)

   Generate labels for x axis in degrees.


.. py:function:: xlabels_m(ax, pad=15, num=10)

   Generate labels for x axis in metres.


.. py:function:: ylabels_dd(ax, crs, x, pad=20, num=10)

   Generate labels for y axis in degrees.


.. py:function:: ylabels_m(ax, pad=15, num=10)

   Generate labels for y axis in metres.


.. py:function:: set_northscale(ax, crs, showlog = print)

   Set the north arrow and the scale bar.

   :param ax: Primary Matplotlib axes.
   :param crs: PyProj crs of data
   :param showlog: Show information using a function, by default print


.. py:function:: set_north(ax, crs, showlog = print)

   Set the north arrow and the scale bar.

   :param ax: Primary Matplotlib axes.
   :param crs: PyProj crs of data
   :param showlog: Show information using a function, by default print


.. py:function:: set_scale(ax, crs, showlog = print)

   Set the north arrow and the scale bar.

   :param ax: Primary Matplotlib axes.
   :param crs: PyProj crs of data
   :param showlog: Show information using a function, by default print


.. py:function:: tick_formatter(x, pos)

   Format thousands separator in ticks for plots.

   :param x: Number to be formatted.
   :param pos: Position of tick.

   :returns: Formatted coordinate.
   :rtype: :py:class:`str`


