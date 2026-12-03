pygmi.pfmod.iodefs
==================

.. py:module:: pygmi.pfmod.iodefs

.. autoapi-nested-parse::

   Import and export potential field 3D model data.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.iodefs.ImportMod3D
   pygmi.pfmod.iodefs.ExportMod3D
   pygmi.pfmod.iodefs.Exportkmz
   pygmi.pfmod.iodefs.MessageCombo


Module Contents
---------------

.. py:class:: ImportMod3D(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import Data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.
      :type nodialog: :py:class:`bool`, *optional*

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: import_leapfrog_csv(filename)

      Import leapfrog csv block models.

      :param filename: Input filename.



   .. py:method:: import_ascii_xyz_model(filename)

      Use to import ASCII XYZ Models of the form x,y,z,label.

      :param filename: Input filename.



   .. py:method:: dict2lmod(indict, pre = '')

      Convert a dictionary to a LithModel.

      :param indict: Imported dictionary.
      :param pre: Text. The default is ''.



.. py:class:: ExportMod3D(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Export 3D model data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: savemodel()

      Save model.



   .. py:method:: lmod2dict(outdict, pre = '')

      Convert LithModel to a dictionary.

      :param outdict: Output dictionary.
      :param pre: Text. The default is ''.

      :returns: Output dictionary.
      :rtype: :py:class:`dict`



   .. py:method:: mod3dtocsv()

      Save the 3D model in a csv file.



   .. py:method:: mod3dtokmz()

      Save the 3D model and grids in a kmz file.

      Only the boundary of the area is in degrees. The actual coordinates
      are still in meters.




   .. py:method:: mod3dtoshp(nodialog = False)

      Save the 3D model and grids in a shapefile file.

      Only the boundary of the area is in degrees. The actual coordinates
      are still in meters.

      :param nodialog: Run without a dialog. The default is False.



.. py:class:: Exportkmz(wkt, parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Export kmz dialog.

   :param parent: Reference to the parent routine. The default is None.
   :param wkt: Well Known Text (wkt) representation of the projection.


   .. py:method:: setupui()

      Set up UI.



.. py:class:: MessageCombo(combotext, parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Message combo box.

   :param parent: Reference to the parent routine. The default is None.
   :param combotext: List of text for combo.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: acceptall()

      Accept option.

      :returns: Returns current text.
      :rtype: :py:class:`str`



