pygmi.bholes.graphs
===================

.. py:module:: pygmi.bholes.graphs

.. autoapi-nested-parse::

   Methods to plot borehole data via the context menu.



Classes
-------

.. autoapisummary::

   pygmi.bholes.graphs.PlotLog


Functions
---------

.. autoapisummary::

   pygmi.bholes.graphs.gethatch
   pygmi.bholes.graphs.commentprep
   pygmi.bholes.graphs.chkname


Module Contents
---------------

.. py:class:: PlotLog(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Class to plot the borehole log.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_band()

      Combo box to choose the borehole to display.



   .. py:method:: load_hatch()

      Load all hatchings.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_legend(df, hatch, clith, col, stratcol)

      Update the plot legend.

      :param df: Dataframe containing the data.
      :param hatch: Hatchings.
      :param clith: Lithology text.
      :param col: Colours.
      :param stratcol: Stratigraphy colour.



   .. py:method:: update_log(df, hatch, col, stratcol)

      Update the borehole log plot.

      :param df: Dataframe containing the data.
      :param hatch: Hatchings.
      :param col: Colours.
      :param stratcol: Stratigraphy colour.



.. py:function:: gethatch(svgfile)

   Get hatching from an SVG file, to be used on the log.

   :param svgfile: SVG filename.
   :type svgfile: :py:class:`str`

   :returns: * **pverts** (:py:class:`dict`) -- Vertices.
             * **pcodes** (:py:class:`dict`) -- Codes.


.. py:function:: commentprep(mystring, slen = 50)

   Create the correct case for a string and inserts carriage returns.

   :param mystring: String to correct.
   :param slen: String length. The default is 50.

   :returns: Output string.
   :rtype: :py:class:`str`


.. py:function:: chkname(iname)

   Check a filename for illegal characters.

   :param iname: Input filename.

   :returns: Corrected filename.
   :rtype: :py:class:`str`


