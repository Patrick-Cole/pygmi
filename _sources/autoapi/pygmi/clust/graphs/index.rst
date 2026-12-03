pygmi.clust.graphs
==================

.. py:module:: pygmi.clust.graphs

.. autoapi-nested-parse::

   Routines to plot cluster data.



Classes
-------

.. autoapisummary::

   pygmi.clust.graphs.PlotRaster
   pygmi.clust.graphs.PlotBars
   pygmi.clust.graphs.PlotMembership
   pygmi.clust.graphs.PlotVRCetc


Module Contents
---------------

.. py:class:: PlotRaster(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Raster Class GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_classes(data1)

      Update the class plot.

      :param data1: Input raster dataset.



.. py:class:: PlotBars(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Bar Class GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_bars(data1, rdata)

      Update the class plot.

      :param data1: Input raster dataset containing classes.
      :param rdata: Input raster dataset containing data.



.. py:class:: PlotMembership(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Fuzzy Membership data GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: change_band_two()

      Combo box to choose band.



   .. py:method:: update_membership(data1, mem)

      Update membership plot.

      :param data1: Raster dataset.
      :param mem: Membership.



.. py:class:: PlotVRCetc(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot VRC, NCE, OBJ and XBI GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo to change band.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_scatter(x, y)

      Update the scatter plot.

      :param x: X coordinates (Number of classes).
      :param y: Y Coordinates.



   .. py:method:: update_wireframe(x, y, z)

      Update the wireframe plot.

      :param x: Iteration number.
      :param y: Number of classes.
      :param z: z coordinate.



