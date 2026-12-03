pygmi.raster.cliptozoom
=======================

.. py:module:: pygmi.raster.cliptozoom

.. autoapi-nested-parse::

   Clip to zoom.

   This module allows a raster dataset to be clipped to the current zoomed extents.



Classes
-------

.. autoapisummary::

   pygmi.raster.cliptozoom.ClipToZoom


Module Contents
---------------

.. py:class:: ClipToZoom(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Clip to zoom GUI Class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose band.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: update_raster(data1, cmap)

      Update the raster plot.

      :param data1: Raster dataset to be used
      :param cmap: Matplotlib colormap description



