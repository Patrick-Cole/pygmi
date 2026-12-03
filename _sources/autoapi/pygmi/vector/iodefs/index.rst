pygmi.vector.iodefs
===================

.. py:module:: pygmi.vector.iodefs

.. autoapi-nested-parse::

   Import and export of vector data.



Classes
-------

.. autoapisummary::

   pygmi.vector.iodefs.ColumnSelect
   pygmi.vector.iodefs.ImportVector
   pygmi.vector.iodefs.ImportXYZ
   pygmi.vector.iodefs.ImportVoxel
   pygmi.vector.iodefs.ExportXYZ
   pygmi.vector.iodefs.ExportVector
   pygmi.vector.iodefs.ExportVoxel


Functions
---------

.. autoapisummary::

   pygmi.vector.iodefs.import_ubc
   pygmi.vector.iodefs.export_ubc
   pygmi.vector.iodefs.get_GXYZ
   pygmi.vector.iodefs.get_intrepid


Module Contents
---------------

.. py:class:: ColumnSelect(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   A combobox to select vector columns.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: ImportVector(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to import vector data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: change_bounds()

      Change the bounds combo.



   .. py:method:: get_sfile()

      Get the filename and crs and bounds.



   .. py:method:: set_bounds(bounds)

      Set the bounds.

      :param bounds: Bounds defined as (xmin, ymin, xmax, ymax).



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: ImportXYZ(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to import XYZ data.

   This class imports tabular data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: get_GXYZ()

      Get Geosoft XYZ.

      :returns: Pandas DataFrame.
      :rtype: :py:class:`DataFrame`



   .. py:method:: get_delimited(delimiter = ',')

      Get a delimited file.

      :param delimiter: Delimiter type. The default is ','.

      :returns: Pandas DataFrame.
      :rtype: :py:class:`DataFrame`



   .. py:method:: get_excel()

      Get an Excel spreadsheet.

      :returns: Pandas DataFrame.
      :rtype: :py:class:`DataFrame`



.. py:class:: ImportVoxel(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to import voxel data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: ExportXYZ(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to export XYZ data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:class:: ExportVector(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to export vector data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:class:: ExportVoxel(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to export voxel data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: import_ubc(ifile)

   Import a 3D UBC mesh and model.

   :param ifile: Input file name.

   :returns: Imported voxel model.
   :rtype: :py:class:`VoxModel`


.. py:function:: export_ubc(ofile, data)

   Export a section to a 3D UBC mesh and model.

   :param ofile: Output file name.
   :param data: Dataset to export.


.. py:function:: get_GXYZ(ifile, showlog = print, piter = iter)

   Get Geosoft XYZ.

   :param ifile: Input file name.
   :param showlog: Routine to show text messages. The default is print.
   :param piter: Progress bar iterable, default is iter.

   :returns: Pandas dataframe.
   :rtype: :py:class:`DataFrame`


.. py:function:: get_intrepid(ifile, showlog = print, piter = iter)

   Get Intrepid Database.

   :param ifile: Input file name.
   :param showlog: Routine to show text messages. The default is print.
   :param piter: Progress bar iterable, default is iter.

   :returns: Pandas Dataframe.
   :rtype: :py:class:`DataFrame`


