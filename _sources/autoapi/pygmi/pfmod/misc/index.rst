pygmi.pfmod.misc
================

.. py:module:: pygmi.pfmod.misc

.. autoapi-nested-parse::

   These are miscellaneous functions for the pfmod routines.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.misc.ProgressBar
   pygmi.pfmod.misc.MergeMod3D


Functions
---------

.. autoapisummary::

   pygmi.pfmod.misc.update_lith_lw
   pygmi.pfmod.misc.gmerge


Module Contents
---------------

.. py:function:: update_lith_lw(lmod, lwidget)

   Update the lithology list widget.

   :param lmod: 3D model.
   :param lwidget: List widget.

   :rtype: :py:class:`None.`


.. py:class:: ProgressBar(pbar, pbarmain)

   Wrapper for a progress bar. It consists of two progress bars.

   :param pbar: Progress bar.
   :param pbarmain: Main progress bar.


   .. py:method:: incr()

      Increase value by one.



   .. py:method:: iter(iterable)

      Iterate routine.

      :param iterable: Iterable.

      :Yields: :py:class:`object` -- Object in iterable.



   .. py:method:: incrmain(i = 1)

      Increase value by i.

      :param i: Iteration step. The default is 1.



   .. py:method:: maxall()

      Set all progress bars to maximum value.



   .. py:method:: resetall(maximum = 1, mmax = 1)

      Set min and max and resets all bars to 0.

      :param maximum: Maximum value. The default is 1.
      :param mmax: Maximum value. The default is 1.



   .. py:method:: resetsub(maximum = 1)

      Set min and max and resets sub bar to 0.

      :param maximum: Maximum value. The default is 1.



   .. py:method:: busysub()

      Busy.



.. py:class:: MergeMod3D(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Perform Merge of two models.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.
      :type nodialog: :py:class:`bool`, *optional*

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.

      :returns: True if successful, False otherwise
      :rtype: :py:class:`bool`



.. py:function:: gmerge(primary, secondary, xrange = None, yrange = None)

   Routine used to merge two grids.

   :param primary: PyGMI raster dataset.
   :param secondary: PyGMI raster dataset.
   :param xrange: List containing range of minimum and maximum X. The default is None.
   :param yrange: List containing range of minimum and maximum Y. The default is None.

   :returns: PyGMI raster dataset.
   :rtype: :py:class:`Data`


