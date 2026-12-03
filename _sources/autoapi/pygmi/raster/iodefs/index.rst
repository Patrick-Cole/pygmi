pygmi.raster.iodefs
===================

.. py:module:: pygmi.raster.iodefs

.. autoapi-nested-parse::

   Import and export routines for raster data.



Classes
-------

.. autoapisummary::

   pygmi.raster.iodefs.BandSelect
   pygmi.raster.iodefs.ImportData
   pygmi.raster.iodefs.ImportRGBData
   pygmi.raster.iodefs.ExportData


Functions
---------

.. autoapisummary::

   pygmi.raster.iodefs.clusterprep
   pygmi.raster.iodefs.get_ascii
   pygmi.raster.iodefs.get_raster
   pygmi.raster.iodefs.get_bil
   pygmi.raster.iodefs.get_geopak
   pygmi.raster.iodefs.get_geosoft
   pygmi.raster.iodefs.export_raster
   pygmi.raster.iodefs.calccov


Module Contents
---------------

.. py:class:: BandSelect(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   A combobox to select data bands.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:class:: ImportData(parent=None, ifile='', filt='')

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import Data GUI - Interfaces with rasterio routines.

   :param parent: Reference to the parent routine. The default is None.
   :param ifile: Input file. The default is ''.
   :type ifile: :py:class:`str`, *optional*
   :param filt: File filter. The default is ''.
   :type filt: :py:class:`str`, *optional*


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: ImportRGBData(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import RGB Image GUI- Interfaces with rasterio routines.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: clusterprep(dat)

   Prepare Cluster data from raster data.

   :param dat: List of PyGMI datasets.

   :returns: List of PyGMI datasets.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_ascii(ifile)

   Import ascii raster dataset.

   :param ifile: Filename to import.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_raster(ifile, *, nval = None, piter = ProgressBarText().iter, showlog = print, iraster = None, driver = None, bounds = None, tnames = None, metaonly = False, out_shape = None, firstbandonly = False)

   Get raster dataset.

   This function loads a raster dataset off the disk using the rasterio
   libraries. It returns the data in a PyGMI data object.

   :param ifile: filename to import
   :param nval: Nodata/null value. The default is None.
   :param piter: progress bar iterable, default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param iraster: Incremental raster import, to import a section of a file.
                   The tuple is (xoff, yoff, xsize, ysize). The default is None.
   :param driver: GDAL raster driver name. The default is None.
   :param bounds: Bounds of data to import as (left, bottom, right, top)
   :param tnames: list of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.
   :param out_shape: Tuple describing the output array's shape.
   :param firstbandonly: Import the first band of the data only.

   :returns: Raster dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_bil(ifile, bands, cols, rows, dtype, *, piter = iter, iraster = None, interleave = 'LINE')

   Get BIL format file.

   This routine is called from get_raster

   :param ifile: filename to import
   :param bands: Number of bands.
   :param cols: Number of columns.
   :param rows: Number of rows.
   :param dtype: Data type.
   :param piter: Progress bar iterable.
   :param iraster: Incremental raster import, to import a section of a file.
                   The tuple is (xoff, yoff, xsize, ysize). The default is None.
   :param interleave: Band interleave. Default is 'LINE'

   :returns: Dataset imported
   :rtype: :py:class:`ndarray`


.. py:function:: get_geopak(hfile)

   Geopak Import.

   :param hfile: filename to import

   :returns: PyGMI raster dataset.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_geosoft(hfile)

   Get Geosoft file (uncompressed).

   :param hfile: filename to import

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:class:: ExportData(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Export Data GUI.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: ofile

      output file name.

      :type: :py:class:`str`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: run(option = None)

      Entry point into the routine, used to run context menu item.

      :param option: A string option. The default is None.



   .. py:method:: acceptall()

      Accept choice.



   .. py:method:: export_ubc(data)

      Export a section to a 3D UBC mesh and model.

      :param data: Dataset to export.



   .. py:method:: export_gxf(data)

      Export GXF data.

      :param data: Dataset to export.



   .. py:method:: export_surfer(data)

      Routine to export a surfer binary grid.

      :param data: dataset to export



   .. py:method:: export_ascii(data)

      Export ASCII file.

      :param data: Dataset to export



   .. py:method:: export_ascii_xyz(data)

      Export an ASCII xyz file.

      :param data: Dataset to export.



   .. py:method:: get_filename(data, ext)

      Get a valid filename in the case of multi band image.

      :param data: dataset to get filename from
      :param ext: filename extension to use

      :returns: Output filename.
      :rtype: :py:class:`str`



   .. py:method:: get_ofile()

      Get output directory.



.. py:function:: export_raster(ofile, dat, *, drv = 'GTiff', piter = ProgressBarText().iter, compression = 'NONE', bandsort = True, showlog = print, updatestats = True)

   Export to rasterio format.

   :param ofile: Output file name.
   :param dat: Dataset to export
   :param drv: name of the rasterio driver to use
   :param piter: Progressbar iterable. The default is None.
   :param compression: Compression for GeoTIFF. Can be NONE, DEFLATE or ZSTD. The default is NONE.
   :param bandsort: sort the bands by dataid. The default is True
   :param showlog: Show information using a function. The default is print.
   :param updatestats: Update statistics in exported file.


.. py:function:: calccov(data, showlog = print)

   Calculate covariance from PyGMI Data.

   This routine assumes all bands are co-located, with the same size.
   Otherwise, run lstack first.

   :param data: List of PyGMI data.
   :param showlog: Show information using a function. The default is print.

   :returns: Covariances.
   :rtype: :py:class:`ndarray`


