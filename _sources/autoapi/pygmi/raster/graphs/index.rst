pygmi.raster.graphs
===================

.. py:module:: pygmi.raster.graphs

.. autoapi-nested-parse::

   Plot Raster Data.

   This module provides a variety of methods to plot raster data via the context
   menu. The following are supported:

    * Correlation coefficients
    * Images
    * Surfaces
    * Histograms
    * Scatterplots



Classes
-------

.. autoapisummary::

   pygmi.raster.graphs.PlotCCoef
   pygmi.raster.graphs.PlotRaster
   pygmi.raster.graphs.PlotSurface
   pygmi.raster.graphs.PlotScatter
   pygmi.raster.graphs.PlotHist


Functions
---------

.. autoapisummary::

   pygmi.raster.graphs.check_bands
   pygmi.raster.graphs.corr2d


Module Contents
---------------

.. py:class:: PlotCCoef(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot 2D Correlation Coefficients.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_ccoef(data1, dmat)

      Update the correlation coefficient plot.

      :param data1: Raster dataset to be used.
      :param dmat: Dummy matrix of numbers to be plotted using pcolor.



.. py:class:: PlotRaster(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Raster Class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: format_coord(x, y)

      Set format coordinate for section plot.

      :param x: X coordinate.
      :param y: Y coordinate.

      :returns: Output string to display.
      :rtype: :py:class:`str`



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_raster(data1, cmap, plotlog, aspect = 1, interp = 'none')

      Update the raster plot.

      :param data1: Raster dataset to be used in contouring
      :param cmap: Matplotlib colormap description
      :param plotlog: Use a logarithmic colour scale.
      :param aspect: Aspect ratio of colour bar.



.. py:class:: PlotSurface(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Surface Class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: closeEvent(event)

      Close event.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: slider()

      Vertical slider used to scale 3D view.



.. py:class:: PlotScatter(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Hexbin Class.

   A Hexbin is a type of scatter plot which is raster.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_hexbin(data1, data2)

      Update the hexbin plot.

      :param data1: Raster dataset to be used
      :param data2: Raster dataset to be used



.. py:class:: PlotHist(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Histogram Class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_hist(data1, ylog, iscum)

      Update the histogram plot.

      :param data1: Raster dataset to be used
      :param ylog: Boolean for a log scale on y-axis.
      :param iscum: Boolean for a cumulative distribution.



.. py:function:: check_bands(data)

   Check that band sizes are the same.

   :param data: PyGMI raster dataset.

   :returns: **chk** -- True if sizes are the same, False otherwise.
   :rtype: :py:class:`bool`


.. py:function:: corr2d(idat1, idat2)

   Calculate the 2D correlation.

   :param idat1: Dataset 1 for use in correlation calculation.
   :param idat2: Dataset 2 for use in correlation calculation.

   :returns: Array of correlation coefficients
   :rtype: :py:class:`ndarray`


