pygmi.raster.dataprep
=====================

.. py:module:: pygmi.raster.dataprep

.. autoapi-nested-parse::

   A set of raster data preparation routines.



Classes
-------

.. autoapisummary::

   pygmi.raster.dataprep.DataCut
   pygmi.raster.dataprep.DataLayerStack
   pygmi.raster.dataprep.DataMerge
   pygmi.raster.dataprep.DataReproj
   pygmi.raster.dataprep.GetProf
   pygmi.raster.dataprep.Metadata
   pygmi.raster.dataprep.RasterToVector
   pygmi.raster.dataprep.RasterToVectorBoundary


Functions
---------

.. autoapisummary::

   pygmi.raster.dataprep.cluster_to_raster
   pygmi.raster.dataprep.get_shape_bounds
   pygmi.raster.dataprep.merge_median_last
   pygmi.raster.dataprep.merge_median_first
   pygmi.raster.dataprep.merge_order
   pygmi.raster.dataprep.mosaic
   pygmi.raster.dataprep.redistribute_vertices
   pygmi.raster.dataprep.trim_raster
   pygmi.raster.dataprep.verticalp


Module Contents
---------------

.. py:class:: DataCut(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to Cut Data using shapefiles.

   This class cuts raster datasets using a boundary defined by a polygon
   shapefile.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: DataLayerStack(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Data Layer Stack GUI.

   This class merges datasets which have different rows and columns. It
   resamples them so that they have the same rows and columns.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: dxy_change()

      Update dxy.

      This is the size of a grid cell in the x and y directions.




   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




.. py:class:: DataMerge(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Data merge or mosaic GUI.

   This class merges datasets which have different rows and columns. It
   resamples them so that they have the same rows and columns.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: method_change()

      Change method.



   .. py:method:: get_idir()

      Get the input directory.



   .. py:method:: get_sfile()

      Get the input shapefile.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.
      :type nodialog: :py:class:`bool`, *optional*

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: merge_different()

      Merge files with different numbers of bands and/or band order.

      This uses more memory, but is flexible.

      :returns: Success of routine.
      :rtype: :py:class:`bool`



.. py:class:: DataReproj(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Raster reprojection GUI.

   This class reprojects datasets using the rasterio routines.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.




   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: GetProf(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to extract a profile from a raster dataset.

   This class extracts a profile from a raster dataset using a line shapefile.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: Metadata(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Edit raster metadata.

   This class allows the editing of the metadata for a raster dataset using a
   GUI.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: banddata

      band data

      :type: :py:class:`dictionary`

   .. attribute:: bandid

      dictionary of strings containing band names.

      :type: :py:class:`dictionary`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: acceptall()

      Accept option.



   .. py:method:: rename_id()

      Rename the band name.



   .. py:method:: update_vals()

      Update the values on the interface.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



.. py:class:: RasterToVector(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Raster to vector GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: RasterToVectorBoundary(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Raster to vector boundary GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: cluster_to_raster(indata)

   Convert cluster datasets to raster datasets.

   Some routines will not understand the datasets produced by cluster
   analysis routines, since they are designated 'Cluster' and not 'Raster'.
   This provides a work-around for that.

   :param indata: Dictionary of PyGMI datasets (Data).

   :returns: Dictionary of PyGMI datasets (Data).
   :rtype: :py:class:`dict`


.. py:function:: get_shape_bounds(sfile, crs = None, showlog = print)

   Get bounds from a shape file.

   :param sfile: Filename for shapefile.
   :param crs: Target CRS for shapefile
   :param showlog: Display information. The default is print.

   :returns: Rasterio bounds.
   :rtype: :py:class:`tuple` of :py:class:`floats`


.. py:function:: merge_median_last(merged_data, new_data, merged_mask, new_mask, index = None, roff = None, coff = None)

   Merge using median for rasterio, taking minimum value.

   :param merged_data: Old data.
   :param new_data: New data to merge to old data.
   :param merged_mask: Old mask.
   :param new_mask: New mask.
   :param index: index of the current dataset within the merged dataset collection.
                 The default is None.
   :param roff: row offset in base array. The default is None.
   :param coff: col offset in base array. The default is None.


.. py:function:: merge_median_first(merged_data, new_data, merged_mask, new_mask, index = None, roff = None, coff = None)

   Merge using median for rasterio, taking minimum value.

   :param merged_data: Old data.
   :type merged_data: :py:class:`numpy array`
   :param new_data: New data to merge to old data.
   :type new_data: :py:class:`numpy array`
   :param merged_mask: Old mask.
   :type merged_mask: :py:class:`float`
   :param new_mask: New mask.
   :type new_mask: :py:class:`float`
   :param index: index of the current dataset within the merged dataset collection.
                 The default is None.
   :type index: :py:class:`int`, *optional*
   :param roff: row offset in base array. The default is None.
   :type roff: :py:class:`int`, *optional*
   :param coff: col offset in base array. The default is None.
   :type coff: :py:class:`int`, *optional*


.. py:function:: merge_order(ifiles, igeoms)

   Sort data in an order which ensures overlaps.

   :param ifiles: list of filenames
   :param igeoms: list of geometries

   :returns: list of filenames
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: mosaic(dat, *, idir = None, bfile = None, bandstofiles = False, piter = iter, showlog = print, singleband = False, forcetype = None, shifttomedian = False, tmpdir = None, nodata = None, method = 'first', res = None, ifiles = None, resampling = 'nearest')

   Merge files with different numbers of bands and/or band order.

   This uses more memory, but is flexible.

   :param dat: List of PyGMI data bands to be merged. Can be empty if idir is
               provided.
   :param idir: Directory where file to be mosaiced are found. The default is None.
   :param bfile: Path to boundary file. Can be shapefile or raster. The default is None.
   :param bandstofiles: Export output bands to files. The default is False.
   :param piter: Progress bar iterable. The default is iter.
   :param showlog: Function for printing text. The default is print.
   :param singleband: Ignore band names, since there is only one band. The default is False.
   :param forcetype: Force input data type. The default is None.
   :param shifttomedian: Shift bands to median value. The default is False.
   :param tmpdir: Alternate directory for temporary files. The default is None.
   :param nodata: Nodata value. The default is None.
   :param method: Mosaic method. Can be 'first', 'last', 'min', 'max',
                  'merge_median_last' or 'merge_median_first. The default is 'first'.
   :param res: Output resolution. Can be a tuple. The default is None.
   :param ifiles: List of input files.
   :param resampling: Resampling type to use.

   :returns: Output mosaiced dataset.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: redistribute_vertices(geom, distance)

   Redistribute vertices in a geometry.

   From https://stackoverflow.com/questions/34906124/
   interpolating-every-x-distance-along-multiline-in-shapely,
   and by Mike-T.

   :param geom: Geometry from geopandas.
   :param distance: sampling distance.

   :raises ValueError: Error when there is an unknown geometry.

   :returns: New geometry.
   :rtype: :py:class:`BaseGeometry`


.. py:function:: trim_raster(olddata)

   Trim nulls from a raster dataset.

   This function trims entire rows or columns of data which are masked,
   and are on the edges of the dataset. Masked values are set to the null
   value.

   :param olddata: PyGMI dataset.

   :returns: Trimmed PyGMI dataset.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: verticalp(data, order = 1, showlog = print, piter = iter)

   Vertical derivative.

   :param data: Input raster data.
   :param order: Order. The default is 1.
   :param showlog: Function for printing text. The default is print.
   :param piter: Progress bar iterable. The default is iter.

   :returns: Output data
   :rtype: :py:class:`ndarray`


