pygmi.raster.reproj
===================

.. py:module:: pygmi.raster.reproj

.. autoapi-nested-parse::

   Raster reprojection functions.



Classes
-------

.. autoapisummary::

   pygmi.raster.reproj.GroupProj


Functions
---------

.. autoapisummary::

   pygmi.raster.reproj.data_reproject
   pygmi.raster.reproj.getepsgcodes
   pygmi.raster.reproj.transform_exists


Module Contents
---------------

.. py:class:: GroupProj(title = 'Projection', parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QWidget`


   Group Projection GUI widget.

   :param parent: Reference to the parent routine. The default is None.
   :param title: Title for QGroupBox - self.gbox.


   .. py:method:: set_current(wkt)

      Set new WKT for current option.

      :param wkt: Well Known Text descriptions for coordinates (WKT).



   .. py:method:: combo_datum_change()

      Change datum combo.



   .. py:method:: combo_change()

      Change Combo.



.. py:function:: data_reproject(data, ocrs, otransform = None, orows = None, ocolumns = None, icrs = None, showlog = print, forcereproj = False)

   Reproject dataset.

   :param data: PyGMI dataset.
   :param ocrs: output crs.
   :param otransform: Output affine transform. The default is None.
   :param orows: output rows. The default is None.
   :param ocolumns: output columns. The default is None.
   :param icrs: input crs. The default is None.
   :param showlog: Display information. The default is print.
   :param forcereproj: Force a reprojection, the default is False.

   :returns: Reprojected dataset.
   :rtype: :py:class:`Data`


.. py:function:: getepsgcodes()

   Routine used to get a list of EPSG codes.

   :returns: Dictionary of codes per projection in WKT format.
   :rtype: :py:class:`dict`


.. py:function:: transform_exists(crs_from_id, crs_to_id)

   Check if transform exists.

   :param crs_from_id: CRS input definition.
   :param crs_to_id: CRS output definition.

   :returns: True if a transformation exists, False otherwise.
   :rtype: :py:class:`bool`


