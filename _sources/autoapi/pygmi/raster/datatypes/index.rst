pygmi.raster.datatypes
======================

.. py:module:: pygmi.raster.datatypes

.. autoapi-nested-parse::

   Classes for raster data types and conversion routines.



Classes
-------

.. autoapisummary::

   pygmi.raster.datatypes.Data
   pygmi.raster.datatypes.RasterMeta


Functions
---------

.. autoapisummary::

   pygmi.raster.datatypes.bounds_to_transform
   pygmi.raster.datatypes.bounds_intersection
   pygmi.raster.datatypes.deepcopy_nested_dict
   pygmi.raster.datatypes.numpy_to_pygmi
   pygmi.raster.datatypes.pygmi_to_numpy


Module Contents
---------------

.. py:function:: bounds_to_transform(bounds, dxy)

   Create a raster transform from vector grid bounds and dxy.

   This accounts for the situation where xmax and ymax need to be readjusted
   slightly because dxy does not divide perfectly into bounds. It also adds
   dxy/2 buffer. Therefore it cannot be used with raster bounds.

   :param bounds: Bounds of data as (left, bottom, right, top)
   :param dxy: Raster pixel size.

   :returns: * **transform** (:py:class:`Affine`) -- Rasterio transform.
             * **shape** (:py:class:`tuple`) -- Tuple of rows, cols.


.. py:function:: bounds_intersection(dataset, bounds, showlog = print)

   Find the intersection between some bounds and a dataset.

   :param dataset: Rasterio dataset.
   :param bounds: Bounds of data as (left, bottom, right, top).
   :param showlog: Display information. The default is print.

   :returns: * **window** (:py:class:`Windows`) -- Intersection area as window.
             * **newbounds** (:py:class:`tuple`) -- Intersection area as bounds.


.. py:class:: Data

   PyGMI Data Object.

   .. attribute:: data

      Array to contain raster data

      :type: :py:class:`MaskedArray`

   .. attribute:: extent

      Extent of data as (left, right, bottom, top)

      :type: :py:class:`tuple`

   .. attribute:: bounds

      Bounds of data as (left, bottom, right, top)

      :type: :py:class:`tuple`

   .. attribute:: xdim

      X-dimension of grid cell

      :type: :py:class:`float`

   .. attribute:: ydim

      Y-dimension of grid cell

      :type: :py:class:`float`

   .. attribute:: dataid

      Band name or id

      :type: :py:class:`str`

   .. attribute:: nodata

      Grid null or no data value

      :type: :py:class:`float`

   .. attribute:: units

      Description of units to be used with colour bars

      :type: :py:class:`str`

   .. attribute:: isrgb

      Flag to signify an RGB image.

      :type: :py:class:`bool`

   .. attribute:: metadata

      Miscellaneous metadata for file.

      :type: :py:class:`dictionary`

   .. attribute:: meta

      Rasterio metadata for file.

      :type: :py:class:`dictionary`

   .. attribute:: filename

      Filename of file.

      :type: :py:class:`str`

   .. attribute:: transform

      Rasterio transform. The default is None.

      :type: :py:class:`list` of :py:class:`Affine`, *optional*

   .. attribute:: crs

      Rasterio crs of data

      :type: :py:class:`CRS`

   .. attribute:: datetime

      Date of dataset.

      :type: :py:class:`date`


   .. py:method:: copy(data0 = None, resetmeta = False)

      Make a deepcopy of the function.

      :param data0: Input data to replace old data. Must have same shape.
      :param resetmeta: This will clear metadata during copy. The default is False.

      :returns: PyGMI data type.
      :rtype: :py:class:`Data`



   .. py:method:: in_bounds(bounds)

      Check if dataset is in bounds supplied.

      :param bounds: Bounds of data as (left, bottom, right, top)

      :returns: True if within bounds, otherwise False.
      :rtype: :py:class:`bool`



   .. py:method:: meta_from_rasterio(dataset, bounds = None)

      Set transform, bounds, extent, xdim and ydim from a rasterio dataset.

      :param dataset: Rasterio dataset.
      :param bounds: Bounds of data as (left, bottom, right, top). The default is None.



   .. py:method:: modify_mask(mask, oper = 'or')

      Modify the existing mask with a new one.

      The routine also fills the masked areas with nodata.

      :param mask: Boolean array of new mask to modify old one.
      :param oper: Logical operation to be performed between masks. Can be 'or' or
                   'and'. The default is 'or'.



   .. py:method:: plot(ax)

      Plot data.

      :param ax: Matplotlib axes for plot.



   .. py:method:: set_mask(mask = None)

      Replace the existing mask with a new one.

      The routine also fills the masked areas with nodata.

      :param mask: Boolean array of new mask to modify old one.



   .. py:method:: set_transform(xdim = None, xmin = None, ydim = None, ymax = None, transform = None, iraster = None, rows = None, cols = None)

      Set the transform, xdim, ydim, extent and bounds.

      This requires either transform as input OR xdim, ydim, xmin, ymax.

      :param xdim: X dimension. The default is None.
      :param xmin: X minimum. The default is None.
      :param ydim: Y dimension. The default is None.
      :param ymax: Y maximum. The default is None.
      :param transform: Transform. The default is None.
      :param iraster: Incremental raster import, to import a section of a file.
                      The tuple is (xoff, yoff, xsize, ysize). The default is None.
      :param rows: Rows in dataset. The default is None.
      :param cols: Columns in dataset. The default is None.



   .. py:method:: to_mem()

      Create a rasterio memory file from one band.

      :returns: Rasterio memory file.
      :rtype: :py:class:`MemoryFile`



   .. py:method:: get_vmin_vmax(std = 2.5)

      Get vmin and vmax for use in imshow.

      :param std: Multiplier for standard deviations to include about mean.
                  The default is 2.5.

      :returns: * **vmin** (:py:class:`float`) -- Value minimum.
                * **vmax** (:py:class:`float`) -- Value maximum.



   .. py:method:: get_boundary()

      Get raster boundary.

      Sets self.geometry to a Polygon of the raster boundary.




.. py:class:: RasterMeta

   PyGMI Raster Metadata Object.

   .. attribute:: sensor

      Sensor used to measure data.

      :type: :py:class:`str`

   .. attribute:: filename

      Filename of file.

      :type: :py:class:`str`

   .. attribute:: crs

      Rasterio crs of data.

      :type: :py:class:`CRS`

   .. attribute:: bands

      List of bands in dataset.

      :type: :py:class:`list`

   .. attribute:: tnames

      List fo bands to process.

      :type: :py:class:`list`

   .. attribute:: banddata

      List of band data.

      :type: :py:class:`list`

   .. attribute:: to_sutm

      Flag to convert a file to SUTM.

      :type: :py:class:`bool`

   .. attribute:: datetime

      Date and time of dataset.

      :type: :py:class:`date`

   .. attribute:: nodata

      Grid null or no data value.

      :type: :py:class:`float`


   .. py:method:: fromData(dat)

      Populate class from a Data class.

      :param dat: PyGMI data object.



.. py:function:: deepcopy_nested_dict(data)

   Recursively deep copies a dictionary, safely handling affine.Affine objects.


.. py:function:: numpy_to_pygmi(data, pdata = None, dataid = None)

   Convert an MxN numpy array into a PyGMI data object.

   For convenience, if pdata is defined, parameters from another dataset
   will be used (such as xdim, ydim etc).

   :param data: MxN array
   :param pdata: PyGMI raster dataset
   :param dataid: Name for the band of data.

   :returns: **tmp** -- PyGMI raster dataset
   :rtype: :py:class:`Data`


.. py:function:: pygmi_to_numpy(tmp)

   Convert a PyGMI data object into an MxN numpy array.

   :param tmp: PyGMI raster dataset

   :returns: MxN numpy array
   :rtype: :py:class:`ndarray`


