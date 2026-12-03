pygmi.vector.graphs
===================

.. py:module:: pygmi.vector.graphs

.. autoapi-nested-parse::

   Plot vector data using Matplotlib.



Classes
-------

.. autoapisummary::

   pygmi.vector.graphs.PlotCCoef
   pygmi.vector.graphs.PlotHist
   pygmi.vector.graphs.PlotLines
   pygmi.vector.graphs.PlotLineMap
   pygmi.vector.graphs.PlotRose
   pygmi.vector.graphs.PlotVector


Functions
---------

.. autoapisummary::

   pygmi.vector.graphs.heatmap
   pygmi.vector.graphs.annotate_heatmap
   pygmi.vector.graphs.histogram
   pygmi.vector.graphs.rotate


Module Contents
---------------

.. py:class:: PlotCCoef(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to plot correlation coefficients.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: format_coord(x, y)

      Set format coordinate for correlation coefficient plot.

      :param x: X coordinate.
      :param y: Y coordinate.

      :returns: Output string to display.
      :rtype: :py:class:`str | None`



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: textresize(axes)

      Resize the text on a correlation plot when zooming.

      :param axes: Current Matplotlib axes.



   .. py:method:: update_ccoef()

      Update the plot from point data.



.. py:class:: PlotHist(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to plot histogram from vectors.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_hist(data, col, ylog, iscum)

      Update the histogram plot.

      :param data: Input GeoDataFrame.
      :param col: Label for column to extract.
      :param ylog: Boolean for a log scale on y-axis.
      :param iscum: Boolean for a cumulative distribution.



.. py:class:: PlotLines(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to plot lines.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_lines(r, data)

      Update the plot from point data.

      :param r: Array of distances, for the x-axis
      :param data: Array of data to be plotted on the y-axis



.. py:class:: PlotLineMap(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to plot a line map.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_lmap(data, ival, scale, uselabels)

      Update the plot from line data.

      :param data: Line data
      :param ival: Dictionary key representing the line data channel to be plotted.
      :param scale: Scale of exaggeration for the profile data on the map.
      :param uselabels: Boolean choice whether to use labels or not.



.. py:class:: PlotRose(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to plot rose diagrams.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_rose(data, rtype, nbins = 8, equal = False, mono = False, showmap = True)

      Update the rose diagram plot using vector data.

      :param data: GeoPandas data.
      :param rtype: Rose diagram type. Can be either 0 or 1.
      :param nbins: Number of bins used in rose diagram. The default is 8.
      :param equal: Option for an equal area rose diagram. The default is False.
      :param mono: Option for a monochrome rose diagram. The default is False.
      :param showmap: Option to show a map. The default is True.



.. py:class:: PlotVector(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to plot vectors.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_vector(data, col, style = None)

      Update the plot from vector data.

      :param data: GeoDataFrame.
      :param col: Label for column to extract.
      :param style: Style of colour mapping.



.. py:function:: heatmap(data, row_labels, col_labels, ax, *, cbar_kw = None, cbarlabel = '', **kwargs)

   Create a heatmap from a numpy array and two lists of labels.

   From Matplotlib.org

   :param data: A 2D numpy array of shape (M, N).
   :param row_labels: A list or array of length M with the labels for the rows.
   :param col_labels: A list or array of length N with the labels for the columns.
   :param ax: A `matplotlib.axes.Axes` instance to which the heatmap is plotted.
   :param cbar_kw: A dictionary with arguments to `matplotlib.Figure.colorbar`.  Optional.
   :param cbarlabel: The label for the colorbar.  Optional.
   :param \*\*kwargs: All other arguments are forwarded to `imshow`.

   :returns: * **im** (:py:class:`matplotlib.image.AxesImage`) -- Image for map.
             * **cbar** (:py:class:`matplotlib.colorbar.Colorbar`) -- Colour bar for map


.. py:function:: annotate_heatmap(im, data = None, ivalfmt = '{x:.2f}', textcolors = ('black', 'white'), ithreshold = None, **textkw)

   Annotate a heatmap.

   From Matplotlib.org.

   :param im: The AxesImage to be labelled.
   :param data: Data used to annotate.  If None, the image's data is used.  Optional.
   :param ivalfmt: The format of the annotations inside the heatmap.  This should either
                   use the string format method, e.g. "$ {x:.2f}", or be a
                   `matplotlib.ticker.Formatter`.  Optional.
   :param textcolors: A pair of colours.  The first is used for values below a threshold,
                      the second for those above.  Optional.
   :param ithreshold: Value in data units according to which the colours from textcolors are
                      applied.  If None (the default) uses the middle of the colormap as
                      separation.  Optional.
   :param \*\*textkw: All other arguments are forwarded to each call to `text` used to create
                      the text labels.

   :returns: List of text
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: histogram(x, y = None, xmin = None, xmax = None, bins = 10)

   Histogram.

   Calculate histogram of a set of data. It is different from a
   conventional histogram in that instead of summing elements of
   specific values, this allows the sum of weights/probabilities on a per
   element basis.

   :param x: Input data
   :param y: Input data weights. The default is None.
   :param xmin: Lower value for the bins. The default is None.
   :param xmax: Upper value for the bins. The default is None.
   :param bins: Number of bins. The default is 10.

   :returns: * **hist** (:py:class:`ndarray`) -- The values of the histogram
             * **bin_edges** (:py:class:`ndarray`) -- Bin edges of the histogram


.. py:function:: rotate(origin, point, angle)

   Rotate a point counterclockwise by a given angle around a given origin.

   The angle should be given in radians.

   :param origin: List containing origin point (ox, oy)
   :type origin: :py:class:`list[float]`
   :param point: List containing point to be rotated (px, py)
   :type point: :py:class:`list[float]`
   :param angle: Angle in radians.
   :type angle: :py:class:`float`

   :returns: * **qx** (:py:class:`float`) -- Rotated x-coordinate.
             * **qy** (:py:class:`float`) -- Rotated y-coordinate.


