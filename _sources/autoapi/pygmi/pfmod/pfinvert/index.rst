pygmi.pfmod.pfinvert
====================

.. py:module:: pygmi.pfmod.pfinvert

.. autoapi-nested-parse::

   Magnetic inversion using the SimPEG inversion library.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.pfinvert.MagInvert


Module Contents
---------------

.. py:class:: MagInvert(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   MagInvert - GUI class for magnetic inversion.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: apply_changes()

      Apply changes.



   .. py:method:: choose_combo(combo, dtxt)

      Combo box choice routine.

      :param combo: Combo box.
      :type combo: :py:class:`QComboBox`
      :param dtxt: Text to describe new raster data entry.
      :type dtxt: :py:class:`str`



   .. py:method:: choose_dtm()

      Combo box to choose current DTM.



   .. py:method:: choose_model()

      Choose model file.



   .. py:method:: extgrid(gdata)

      Extrapolates the grid to get rid of nulls.

      Uses a masked grid.

      :param gdata: Raster dataset.
      :type gdata: :py:class:`numpy array`

      :returns: Output dataset.
      :rtype: :py:class:`numpy masked array`



   .. py:method:: get_area()

      Get current grid extents and parameters.



   .. py:method:: init()

      Initialise parameters.



   .. py:method:: upd_layers()

      Update layers.



   .. py:method:: update_model_combos()

      Update model combos.



   .. py:method:: update_combos()

      Update combos.



   .. py:method:: update_vals()

      Update the visible model extent parameters.



   .. py:method:: xycell(dxy)

      Adjust XY dimensions when cell size changes.

      :param dxy: Cell dimension.



   .. py:method:: zcell(d_z)

      Adjust Z dimension when cell size changes.

      :param d_z: Layer thickness.



   .. py:method:: settings(nodialog = False)

      Entry point.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept All.

      Based on the SimPEG example.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



