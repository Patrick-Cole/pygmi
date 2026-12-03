pygmi.pfmod.pfmod_mext
======================

.. py:module:: pygmi.pfmod.pfmod_mext

.. autoapi-nested-parse::

   Model extents display routines for 3D modelling.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.pfmod_mext.MextDisplay


Module Contents
---------------

.. py:class:: MextDisplay(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   MextDisplay - Widget class to call the main interface.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: apply_changes()

      Apply changes.



   .. py:method:: choose_combo(combo, dtxt)

      Combo box choice routine.

      :param combo: Combo box.
      :param dtxt: Text to describe new raster data entry.



   .. py:method:: choose_dtm()

      Combo box to choose current DTM.



   .. py:method:: choose_model()

      Choose model file.



   .. py:method:: extgrid(gdata)

      Extrapolates the grid to get rid of nulls.

      Uses a masked grid.

      :param gdata: Raster dataset.

      :returns: Output dataset.
      :rtype: :py:class:`MaskedArray`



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



   .. py:method:: activate()

      Entry point.



