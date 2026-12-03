pygmi.mt.dataprep
=================

.. py:module:: pygmi.mt.dataprep

.. autoapi-nested-parse::

   A set of data preparation routines for MT data.



Classes
-------

.. autoapisummary::

   pygmi.mt.dataprep.Metadata
   pygmi.mt.dataprep.MyMplCanvas
   pygmi.mt.dataprep.StaticShiftEDI
   pygmi.mt.dataprep.RotateEDI
   pygmi.mt.dataprep.MyMplCanvasPick
   pygmi.mt.dataprep.EditEDI
   pygmi.mt.dataprep.MySlider
   pygmi.mt.dataprep.MyMplCanvas2
   pygmi.mt.dataprep.Occam1D


Functions
---------

.. autoapisummary::

   pygmi.mt.dataprep.tonumber


Module Contents
---------------

.. py:class:: Metadata(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Edit Metadata.

   This class allows the editing of the metadata for MT data using a GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: acceptall()

      Accept option. Updates self.indata.



   .. py:method:: rename_id()

      Rename station name.



   .. py:method:: update_vals()

      Update the values on the interface.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool.`



.. py:class:: MyMplCanvas

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.


   .. py:method:: update_line(data, ival, itype)

      Update the plot from point data.

      :param data: Dictionary of EDI data.
      :param ival: EDI data dictionary key.
      :param itype: Graph type.



.. py:class:: StaticShiftEDI(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Static shift EDI data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




   .. py:method:: apply()

      Apply static shift.



   .. py:method:: reset_data()

      Reset data.



   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: RotateEDI(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Rotate EDI data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




   .. py:method:: apply()

      Apply rotation to data.



   .. py:method:: reset_data()

      Reset data.



   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: MyMplCanvasPick

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.

   This routine will also allow the picking and movement of nodes of data.


   .. py:method:: button_press_callback(event)

      Mouse button release callback.

      :param event: event variable.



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



   .. py:method:: revent(event)

      Resize event.

      :param event: unused.



   .. py:method:: update_line(data, ival = None, itype = None)

      Update the plot from point data.

      :param data: Dictionary of EDI data.
      :param ival: EDI data dictionary key.
      :param itype: Graph type.



.. py:class:: EditEDI(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Edit EDI Class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




   .. py:method:: apply()

      Apply edited data.



   .. py:method:: reset_data()

      Reset data.



   .. py:method:: change_band()

      Combo to choose band.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: MySlider(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QSlider`


   My Slider.

   Custom class which allows clicking on a horizontal slider bar with slider
   moving to click in a single step.


   .. py:method:: mousePressEvent(event)

      Mouse press event.

      :param event: event variable.



   .. py:method:: mouseMoveEvent(event)

      Jump to pointer position while moving.

      :param event: event variable.



.. py:class:: MyMplCanvas2

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.


   .. py:method:: update_line(x, pdata, rdata, *, depths = None, res = None, title = None)

      Update the plot from data.

      :param x: X coordinates (period).
      :type x: :py:class:`numpy array`
      :param pdata: Phase data.
      :type pdata: :py:class:`numpy array`
      :param rdata: Apparent resistivity data.
      :type rdata: :py:class:`numpy array`
      :param depths: Model depths. The default is None.
      :type depths: :py:class:`numpy array`, *optional*
      :param res: Resistivities. The default is None.
      :type res: :py:class:`numpy array`, *optional*
      :param title: Title text. The default is None.
      :type title: :py:class:`str` or :py:obj:`None`, *optional*



.. py:class:: Occam1D(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Occam 1D inversion.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: snum()

      Change solution graph.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




   .. py:method:: apply()

      Invert the data.



   .. py:method:: get_occfile(filename = '')

      Get Occam executable filename.

      :param filename: Occam executable filename. The default is ''.



   .. py:method:: reset_data()

      Reset data.



   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: tonumber(test, alttext = None)

   Check if something is a number or matches alttext.

   :param test: Text to test.
   :param alttext: Alternate text to test. The default is None.

   :returns: Returns a lower case version of alttext, or a number.
   :rtype: :py:class:`str` or :py:class:`int` or :py:class:`float`


