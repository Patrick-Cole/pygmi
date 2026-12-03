pygmi.clust.super_class
=======================

.. py:module:: pygmi.clust.super_class

.. autoapi-nested-parse::

   Supervised Classification tool.



Classes
-------

.. autoapisummary::

   pygmi.clust.super_class.GraphMap
   pygmi.clust.super_class.PolygonInteractor
   pygmi.clust.super_class.SuperClass


Functions
---------

.. autoapisummary::

   pygmi.clust.super_class.dist_point_to_segment


Module Contents
---------------

.. py:class:: GraphMap(parent=None)

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Graph map widget.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: polyint(dat)

      Polygon integrator.

      :param dat: PyGMI dataset/s (pygmi.raster.datatypes.Data) in a dictionary.



   .. py:method:: compute_initial_figure(dat)

      Compute initial figure.

      :param dat: PyGMI dataset/s (pygmi.raster.datatypes.Data) in a dictionary.



   .. py:method:: update_plot(dat)

      Update plot.

      :param dat: PyGMI dataset/s (pygmi.raster.datatypes.Data) in a dictionary.



   .. py:method:: update_class(dat)

      Update plot.

      :param dat: PyGMI dataset in a masked array.



.. py:class:: PolygonInteractor(axtmp, pntxy)

   Bases: :py:obj:`PySide6.QtCore.QObject`


   Polygon Interactor for the supervised classification tool.

   :param axtmp: Matplotlib axis.
   :param pntxy: X and Y mouse coordinates in N by 2 array.

   .. attribute:: epsilon

      Epsilon tolerance for index detection.

      :type: :py:class:`int`

   .. attribute:: polyi_changed

      Qt signal when polygon has changed.

      :type: :py:class:`QtCore.Signal`


   .. py:method:: draw_callback(event = None)

      Draw callback.

      :param event: Draw event object. The default is None.



   .. py:method:: new_poly(npoly = None)

      Create new polygon.

      :param npoly: New polygon coordinates.



   .. py:method:: get_ind_under_point(event)

      Get the index of vertex under point if within epsilon tolerance.

      :param event: Mouse event.

      :returns: Index of vertex under point.
      :rtype: :py:class:`int` or :py:obj:`None`



   .. py:method:: button_press_callback(event)

      Button press callback.

      :param event: Mouse event.



   .. py:method:: button_release_callback(event)

      Button release callback.

      :param event: Mouse Event.



   .. py:method:: update_plots()

      Update plots.



   .. py:method:: motion_notify_callback(event)

      Motion notify on mouse movement.

      :param event: Mouse event.



.. py:class:: SuperClass(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Main supervised classification GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: calculate()

      Calculate new clusters.



   .. py:method:: class_change()

      Routine called when current classification choice changes.



   .. py:method:: calc_metrics()

      Calculate metrics.



   .. py:method:: updatepoly(xycoords = None)

      Update polygon.

      :param xycoords: x, y coordinates. The default is None.



   .. py:method:: oncellchange(row, col)

      Routine activated whenever a cell is changed.

      :param row: Current row.
      :param col: Current column.



   .. py:method:: onrowchange(current, previous)

      Routine activated whenever a row is changed.

      :param current: current table item.
      :param previous: previous table item.



   .. py:method:: on_apoly()

      On add polygon.



   .. py:method:: on_dpoly()

      On delete polygon.



   .. py:method:: on_combo()

      On combo to choose type of plot for data.



   .. py:method:: on_radio()

      On radiobutton to choose type of plot for data.



   .. py:method:: load_shape()

      Load shapefile.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: save_shape()

      Save shapefile.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: init_classifier()

      Initialise classifier.

      :returns: * **classifier** (:py:class:`object`) -- Scikit learn classification object.
                * **lbls** (:py:class:`numpy array`) -- Class labels.
                * **datall** (:py:class:`numpy array`) -- Dataset.
                * **X_test** (:py:class:`numpy array`) -- X test dataset.
                * **y_test** (:py:class:`numpy array`) -- Y test dataset.
                * **tlbls** (:py:class:`numpy array`) -- Class labels.



   .. py:method:: update_class_polys()

      Update class poly summaries.



.. py:function:: dist_point_to_segment(p, s0, s1)

   Dist point to segment.

   Reimplementation of Matplotlib's dist_point_to_segment, after it was
   depreciated. Follows http://geomalgorithms.com/a02-_lines.html

   :param p: Point.
   :param s0: Start of segment.
   :param s1: End of segment.

   :returns: Distance of point to segment.
   :rtype: :py:class:`ndarray`


