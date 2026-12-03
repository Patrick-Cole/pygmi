pygmi.pfmod.pfmod_param
=======================

.. py:module:: pygmi.pfmod.pfmod_param

.. autoapi-nested-parse::

   Parameter display routines for 3D modelling.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.pfmod_param.MergeLith
   pygmi.pfmod.pfmod_param.LithNotes
   pygmi.pfmod.pfmod_param.ParamDisplay


Module Contents
---------------

.. py:class:: MergeLith(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Class to call up a dialog for ranged copying.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



.. py:class:: LithNotes(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Class to call up a dialog for lithology descriptions.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: apply_changes()

      Apply changes.



   .. py:method:: lw_index_change()

      List box in parameter tab for definitions.



   .. py:method:: activate()

      Entry point.



.. py:class:: ParamDisplay(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Widget class to call the main interface.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: add_defs(deftxt = '', getcol = False, lmod = None)

      Add geophysical definitions and make them editable.

      :param deftxt: Definition text. The default is ''.
      :param getcol: Get column. The default is False.
      :param lmod: 3D model. The default is None.



   .. py:method:: apply_lith()

      Apply lithological changes.



   .. py:method:: apply_changes()

      Apply geophysical properties.



   .. py:method:: change_rmi()

      Update spinboxes when rmi is changed.



   .. py:method:: change_magnetization()

      Update spinboxes when magnetization is changed.



   .. py:method:: change_qratio()

      Update spinboxes when qratio is changed.



   .. py:method:: disconnect_spin()

      Disconnect spin boxes.



   .. py:method:: connect_spin()

      Connect spin boxes.



   .. py:method:: change_defs(item)

      Change geophysical definitions.

      :param item: Parameter definition QListWidget item.
      :type item: :py:class:`QListWidget item`



   .. py:method:: get_lith()

      Get parameter definitions.

      :returns: **lith** -- Lithology data.
      :rtype: :py:class:`GeoData`



   .. py:method:: init()

      Initialize parameters.



   .. py:method:: lw_color_change()

      Routine to allow lithologies to have their colors changed.



   .. py:method:: lw_index_change()

      List widget in parameter tab for definitions.



   .. py:method:: add_def()

      Add geophysical definition.



   .. py:method:: rem_defs()

      Remove geophysical definition.



   .. py:method:: merge_defs()

      Merge geophysical definitions.



   .. py:method:: rename_defs()

      Rename a definition.



   .. py:method:: set_lw_colors(lwidget, lmod = None)

      Set list widget colors.

      :param lwidget: Lithology list widget.
      :param lmod: 3D Model. The default is None.



   .. py:method:: activate()

      Entry point.



