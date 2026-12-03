pygmi.clust.graphtool
=====================

.. py:module:: pygmi.clust.graphtool

.. autoapi-nested-parse::

   Multi-function graphing tool for use with cluster analysis.



Classes
-------

.. autoapisummary::

   pygmi.clust.graphtool.GraphHist
   pygmi.clust.graphtool.GraphMap
   pygmi.clust.graphtool.PolygonInteractor
   pygmi.clust.graphtool.ScatterPlot


Functions
---------

.. autoapisummary::

   pygmi.clust.graphtool.dist_point_to_segment


Module Contents
---------------

.. py:class:: GraphHist(parent=None)

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Histogram graph widget.


   .. py:method:: get_hist(bins)

      Routine to get the scattergram with histogram overlay.

      :param bins: Number of bins.

      :returns: Output data.
      :rtype: :py:class:`ndarray`



   .. py:method:: get_clust_scat(bins, dattmp, ctmp)

      Routine to get the scattergram with cluster overlay.

      :param bins: Number of bins.
      :param dattmp: List of PyGMI raster data.
      :param ctmp: Cluster indices.

      :returns: Output data.
      :rtype: :py:class:`ndarray`



   .. py:method:: init_graph()

      Initialize the Graph.



   .. py:method:: polyint()

      Polygon Interactor routine.



   .. py:method:: setup_coords()

      Routine to setup the coordinates for the scattergram.



   .. py:method:: setup_hist()

      Routine to setup the 1D histograms.



   .. py:method:: update_graph(clearaxis = False)

      Draw Routine.

      :param clearaxis: True to clear the axis. The default is False.



.. py:class:: GraphMap

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Map widget.


   .. py:method:: init_graph()

      Initialize the Graph.



   .. py:method:: polyint()

      Polygon Integrator.



   .. py:method:: update_graph()

      Draw routine.



.. py:class:: PolygonInteractor(axtmp, pntxy)

   Bases: :py:obj:`PySide6.QtCore.QObject`


   Polygon Interactor for the graph tool.

   :param axtmp: Matplotlib axis.
   :param pntxy: X and Y mouse coordinates in N by 2 array.

   .. attribute:: epsilon

      Epsilon tolerance for index detection.

      :type: :py:class:`int`

   .. attribute:: polyi_changed

      Qt signal when polygon has changed.

      :type: :py:class:`QtCore.Signal`


   .. py:method:: draw_callback()

      Draw callback.



   .. py:method:: new_poly(npoly)

      Create new Polygon.

      :param npoly: New polygon coordinates.



   .. py:method:: get_ind_under_point(event)

      Get the index of vertex under point if within epsilon tolerance.

      :param event: Mouse event.

      :returns: **ind** -- Index of vertex under point.
      :rtype: :py:class:`int` or :py:obj:`None`



   .. py:method:: button_press_callback(event)

      Button press callback.

      :param event: Mouse event.



   .. py:method:: button_release_callback(event)

      Button release callback.

      :param event: Mouse event.



   .. py:method:: update_plots()

      Update plots.



   .. py:method:: motion_notify_callback(event)

      Mouse notify callback.

      :param event: Mouse event.



.. py:class:: ScatterPlot(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Main graph tool GUI routine.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: on_cp_dpoly()

      On cross plot, delete polygon.



   .. py:method:: on_map_dpoly()

      On map delete polygon.



   .. py:method:: on_cp_combo()

      On cross plot, combo.



   .. py:method:: on_cp_combo2()

      On cross plot, combo 2.



   .. py:method:: on_cp_combo3()

      On cross plot, combo 3.



   .. py:method:: on_map_combo()

      On map combo.



   .. py:method:: on_map_combo2()

      On map combo 2.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: update_map()

      Update map.



   .. py:method:: update_hist()

      Update histogram.



.. py:function:: dist_point_to_segment(p, s0, s1)

   Distance of a point to a line segment.

   Reimplementation of Matplotlib's dist_point_to_segment, after it was
   depreciated. Follows http://geomalgorithms.com/a02-_lines.html

   :param p: Point.
   :param s0: Start of segment.
   :param s1: End of segment.

   :returns: Distance of point to segment.
   :rtype: :py:class:`ndarray`


