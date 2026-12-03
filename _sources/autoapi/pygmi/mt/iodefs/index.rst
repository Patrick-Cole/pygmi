pygmi.mt.iodefs
===============

.. py:module:: pygmi.mt.iodefs

.. autoapi-nested-parse::

   Import and export of EDI data.



Classes
-------

.. autoapisummary::

   pygmi.mt.iodefs.ImportEDI
   pygmi.mt.iodefs.ExportEDI


Functions
---------

.. autoapisummary::

   pygmi.mt.iodefs.get_EDI


Module Contents
---------------

.. py:class:: ImportEDI(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import Data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: get_EDI(ifiles)

   EDI Import.

   :param ifiles: filenames to import

   :returns: Dataset imported
   :rtype: :py:class:`dict`


.. py:class:: ExportEDI(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Export Data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: export_edi(dat)

      Export to EDI format.

      :param dict: dataset to export



