pygmi.maggrv.iodefs
===================

.. py:module:: pygmi.maggrv.iodefs

.. autoapi-nested-parse::

   Routines to import gravity data and associated GPS data.



Classes
-------

.. autoapisummary::

   pygmi.maggrv.iodefs.ImportCG5


Functions
---------

.. autoapisummary::

   pygmi.maggrv.iodefs.get_cg5
   pygmi.maggrv.iodefs.get_cg6
   pygmi.maggrv.iodefs.get_gps
   pygmi.maggrv.iodefs.merge_gpsmag


Module Contents
---------------

.. py:class:: ImportCG5(parent)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import CG-5 data.

   This class imports CG-5 gravimeter data with associated GPS data.

   :param parent: Reference to the parent routine.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: get_cg5(filename = '')

      Get CG-5 filename and load data.

      :param filename: CG-5 filename submitted for testing. The default is ''.



   .. py:method:: get_gps(filename = '')

      Get GPS filename and load data.

      :param filename: GPS filename (csv). The default is ''.



.. py:function:: get_cg5(filename)

   Get CG-5 filename and load data.

   :param filename: CG-5 filename.

   :returns: Gravity data
   :rtype: :py:class:`DataFrame`


.. py:function:: get_cg6(filename)

   Get CG-6 filename and load data.

   :param filename: CG-6 filename.

   :returns: Gravity data
   :rtype: :py:class:`DataFrame`


.. py:function:: get_gps(filename)

   Get GPS filename and load data.

   :param filename: GPS filename (csv).

   :returns: GPS data.
   :rtype: :py:class:`DataFrame`


.. py:function:: merge_gpsmag(cg5file, gpsfile, basethres = 10000.0, cren = None, showlog = print)

   Import and merge GPS and gravity data.

   :param cg5file: Gravity filename for data in CG format.
   :param gpsfile: GPS filename in CSV format.
   :param basethres: Threshold for base station numbers. The default is 10000.
   :param cren: Dictionary of columns to rename. The default is None.
   :param showlog: Display information. The default is print.

   :returns: Dataframe with merged data.
   :rtype: :py:class:`DataFrame`


