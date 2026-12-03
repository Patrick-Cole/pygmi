pygmi.raster.show_table
=======================

.. py:module:: pygmi.raster.show_table

.. autoapi-nested-parse::

   Routine which displays a table graphically with various statistics.



Classes
-------

.. autoapisummary::

   pygmi.raster.show_table.BasicStats
   pygmi.raster.show_table.ClusterStats


Functions
---------

.. autoapisummary::

   pygmi.raster.show_table.basicstats_calc
   pygmi.raster.show_table.savetable


Module Contents
---------------

.. py:class:: BasicStats(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Show a summary of basic stats.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: combo()

      Combo.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: save()

      Save Table.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: basicstats_calc(data)

   Calculate statistics.

   :param data: PyGMI raster dataset.

   :returns: * **bands** (:py:class:`list`) -- Band list, currently only 'Data Column'
             * **cols** (:py:class:`list`) -- Columns for the table
             * **dattmp** (:py:class:`list`) -- List of arrays containing statistics.


.. py:class:: ClusterStats(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Show a summary of basic statistics.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: combo()

      Combo.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: save()

      Save Table.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: savetable(ofile, bands, cols, data)

   Save tabular data.

   :param ofile: Output file name.
   :type ofile: :py:class:`str`
   :param bands: List of bands.
   :type bands: :py:class:`list`
   :param cols: List of column headings.
   :type cols: :py:class:`list`
   :param data: List of arrays containing statistics.
   :type data: :py:class:`list`


