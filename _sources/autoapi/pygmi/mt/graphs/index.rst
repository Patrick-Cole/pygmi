pygmi.mt.graphs
===============

.. py:module:: pygmi.mt.graphs

.. autoapi-nested-parse::

   Plot MT data using Matplotlib.



Classes
-------

.. autoapisummary::

   pygmi.mt.graphs.MyMplCanvas
   pygmi.mt.graphs.PlotPoints
   pygmi.mt.graphs.PlotPhaseTensor


Module Contents
---------------

.. py:class:: MyMplCanvas(width = 8, height = 6, dpi = 100)

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.

   This routine will also allow the picking and movement of nodes of data.

   :param parent: Reference to the parent routine. The default is None.
   :param width: Canvas width.
   :param height: Canvas height.
   :param dpi: Canvas dpi.


   .. py:method:: button_release_callback(event)

      Mouse button release callback.

      :param event: event variable.



   .. py:method:: motion_notify_callback(event)

      Move mouse callback.

      :param event: event variable.



   .. py:method:: onpick(event)

      Picker event.

      :param event: event variable.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: update_line(data, ival, itype)

      Update the plot from point data.

      :param data: Dictionary of EDI data.
      :param ival: EDI data dictionary key.
      :param itype: Graph type.



   .. py:method:: update_phase(edi_list, plot_freq, plot_tipper, ellipse_colorby, ellipse_size, asize, ahwidth, ahlength)

      Update phase.

      :param edi_list: list of EDI files.
      :param plot_freq: Frequency to plot.
      :param plot_tipper: 'y' + 'r' and/or 'i' to plot.
      :param ellipse_colorby: Colour by "skew", "phimin", "phimax"
      :param ellipse_size: Scaling factor for the ellipses.
      :param asize: arrow size.
      :param ahwidth: arrow head width.
      :param ahlength: arrow head length.



.. py:class:: PlotPoints(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot points class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo to choose band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



.. py:class:: PlotPhaseTensor(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot phase tensor.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: reset_data()

      Reset data.



   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: export()

      Export to shapefile.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: saveproj()

      Save project data from class.



