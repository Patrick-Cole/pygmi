pygmi.pfmod.show_table
======================

.. py:module:: pygmi.pfmod.show_table

.. autoapi-nested-parse::

   Routine which displays a table graphically with various statistics.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.show_table.BasicStats3D


Functions
---------

.. autoapisummary::

   pygmi.pfmod.show_table.basicstats3d_calc
   pygmi.pfmod.show_table.savetable


Module Contents
---------------

.. py:class:: BasicStats3D(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Show a summary of basic stats.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: save()

      Save Table.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: basicstats3d_calc(lmod)

   Calculate statistics.

   :param lmod: PyGMI lithology model.

   :returns: * **bands** (:py:class:`list`) -- Band list, currently only 'Data Column'
             * **cols** (:py:class:`list`) -- Columns for the table
             * **dattmp** (:py:class:`list`) -- List of arrays containing statistics.


.. py:function:: savetable(ofile, bands, cols, data)

   Save tabular data.

   :param ofile: Output file name.
   :param bands: List of bands.
   :param cols: List of column headings.
   :param data: List of arrays containing statistics.

   :rtype: :py:class:`None.`


