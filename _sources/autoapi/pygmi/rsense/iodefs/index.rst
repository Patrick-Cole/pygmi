pygmi.rsense.iodefs
===================

.. py:module:: pygmi.rsense.iodefs

.. autoapi-nested-parse::

   Import and export of remote sensing data.



Classes
-------

.. autoapisummary::

   pygmi.rsense.iodefs.ImportData
   pygmi.rsense.iodefs.ImportBatch
   pygmi.rsense.iodefs.ImportSentinel5P
   pygmi.rsense.iodefs.ExportBatch


Functions
---------

.. autoapisummary::

   pygmi.rsense.iodefs.calculate_toa
   pygmi.rsense.iodefs.consolidate_aster_list
   pygmi.rsense.iodefs.convert_ll_to_utm
   pygmi.rsense.iodefs.etree_to_dict
   pygmi.rsense.iodefs.export_batch
   pygmi.rsense.iodefs.files_to_rastermeta
   pygmi.rsense.iodefs.get_data
   pygmi.rsense.iodefs.get_from_rastermeta
   pygmi.rsense.iodefs.get_emit
   pygmi.rsense.iodefs.get_modisv6
   pygmi.rsense.iodefs.get_landsat
   pygmi.rsense.iodefs.get_worldview
   pygmi.rsense.iodefs.get_hyperion
   pygmi.rsense.iodefs.get_sentinel1
   pygmi.rsense.iodefs.get_sentinel2
   pygmi.rsense.iodefs.get_sentinel2_metadata
   pygmi.rsense.iodefs.get_spot
   pygmi.rsense.iodefs.get_aster_zip
   pygmi.rsense.iodefs.get_aster_tif
   pygmi.rsense.iodefs.get_aster_metadata
   pygmi.rsense.iodefs.get_aster_hdf
   pygmi.rsense.iodefs.get_aster_ged
   pygmi.rsense.iodefs.get_aster_ged_bin
   pygmi.rsense.iodefs.get_ternary
   pygmi.rsense.iodefs.set_export_filename
   pygmi.rsense.iodefs.utm_to_south


Module Contents
---------------

.. py:class:: ImportData(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import Data GUI - Interfaces with rasterio routines.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: get_sfile()

      Get the satellite filename.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: ImportBatch(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Batch Import Data Interface.

   This does not actually import data, but rather defines a list of datasets
   to be used by other routines.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: idir

      Input directory.

      :type: :py:class:`str`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: get_sfile(nodialog = False)

      Get the satellite filenames.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: setsensor()

      Set the sensor band data.



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: ImportSentinel5P(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI import Sentinel 5P data and export to shapefile.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: clipchoice()

      Choose clip style.



   .. py:method:: loadshp()

      Load shapefile filename.



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: get_5P_meta()

      Get 5P metadata.

      :returns: Dictionary containing metadata.
      :rtype: :py:class:`dict`



   .. py:method:: get_5P_data(meta)

      Get 5P data.

      :param meta: Dictionary containing metadata.

      :returns: GeoPandas dataframe.
      :rtype: :py:class:`DataFrame`



.. py:class:: ExportBatch(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to export Raster File List.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: click_ternary()

      Click ternary event.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: acceptall()

      Accept choice.



   .. py:method:: get_odir(odir = '')

      Get output directory.

      :param odir: Output directory submitted for testing. The default is ''.



.. py:function:: calculate_toa(dat, showlog = print)

   Top of atmosphere correction.

   Includes VNIR, SWIR and TIR bands.

   :param dat: PyGMI raster dataset
   :param showlog: Routine to show text messages. The default is print.

   :returns: PyGMI raster dataset
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: consolidate_aster_list(flist)

   Consolidate ASTER files from a file list, getting rid of extra files.

   :param flist: List of all filenames.

   :returns: List of consolidated filenames.
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: convert_ll_to_utm(lon, lat)

   Convert latitude and longitude to UTM EPSG code.

   https://stackoverflow.com/a/40140326/4556479

   :param lon: Longitude.
   :param lat: Latitude.

   :returns: EPSG code.
   :rtype: :py:class:`str`


.. py:function:: etree_to_dict(t)

   Convert an ElementTree to dictionary.

   From K3--rnc: https://stackoverflow.com/questions/7684333/converting-xml-to-dictionary-using-elementtree

   :param t: Root.

   :returns: Dictionary of ElementTree items.
   :rtype: :py:class:`dict`


.. py:function:: export_batch(indata, odir, filt, *, tnames = None, piter = ProgressBarText().iter, showlog = print, otype = None, sunfile = None, cell = 25.0, alpha = 0.75)

   Export a batch of files directly from satellite format to disk.

   :param indata: Dictionary containing 'RasterFileList' as one of its keys.
   :param odir: Output Directory.
   :param filt: Type of file to export.
   :param tnames: List of band names to import, in order. the default is None.
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param otype: Output type of file, regular or RGB ternary (with possible sunshading)
   :param sunfile: Either a filename of an external file to be used for sunshading, or an
                   existing band name. the default is None.
   :param cell: Between 1 and 100 - controls sunshade detail. The default is 25.
   :param alpha: How much incident light is reflected (0 to 1). The default is .75.


.. py:function:: files_to_rastermeta(allfiles, piter=iter, showlog = print)

   Import files to a RasterMeta item.

   :param allfiles: List of filenames.
   :param piter: Progress bar iterable. Default is iter.
   :param showlog: Routine to show text messages. The default is print.

   :returns: * **bands** (:py:class:`dict`) -- Bands
             * **tnames** (:py:class:`dict`) -- Sensor types
             * **filelist** (:py:class:`list`) -- List of RasterMeta data.


.. py:function:: get_data(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False, bounds = None)

   Load a raster dataset off the disk using the rasterio libraries.

   It returns the data in a PyGMI data object.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.
   :param bounds: Bounds of data to import as (left, bottom, right, top)

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_from_rastermeta(ldata, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False, bounds = None)

   Import data from a RasterMeta item.

   For convenience a Data object is also accepted as input.

   :param ldata: RasterMeta or Data item.
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the files. The default is False.
   :param bounds: Bounds of data to import as (left, bottom, right, top)

   :returns: List of Data
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_emit(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get EMIT Data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_modisv6(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get MODIS v006 data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_landsat(ifilet, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get Landsat Data.

   :param ifilet: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_worldview(ifilet, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get WorldView Data.

   :param ifilet: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_hyperion(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get Hyperion Data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_sentinel1(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get Sentinel-1 Data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_sentinel2(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False, bounds = None)

   Get Sentinel-2 Data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.
   :param bounds: Bounds of data to import as (left, bottom, right, top)

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_sentinel2_metadata(ifile)

   Get extra metadata from xml files which rasterio does not access.

   :param ifile: Input filename.

   :returns: Output metadata.
   :rtype: :py:class:`dict`


.. py:function:: get_spot(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get Spot DIMAP Data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_aster_zip(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get ASTER zip Data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_aster_tif(ifiles, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get ASTER tif Data.

   :param ifiles: Filenames to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_aster_metadata(ifile)

   Get extra metadata from met files which rasterio does not access.

   :param ifile: Input filename.

   :returns: Output metadata.
   :rtype: :py:class:`dict`


.. py:function:: get_aster_hdf(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get ASTER hdf Data.

   This function needs the original filename to extract the date.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_aster_ged(ifile, piter = ProgressBarText().iter, showlog = print, tnames = None, metaonly = False)

   Get ASTER GED data.

   :param ifile: Filename to import
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.
   :param tnames: List of band names to import, in order. The default is None.
   :param metaonly: Retrieve only the metadata for the file. The default is False.

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_aster_ged_bin(ifile)

   Get ASTER GED binary format.

   Emissivity_Mean_Description: Mean Emissivity for each pixel on grid-box
   using all ASTER data from 2000-2010
   Emissivity_SDev_Description: Emissivity Standard Deviation for each pixel
   on grid-box using all ASTER data from 2000-2010
   Temperature_Mean_Description: Mean Temperature (K) for each pixel on
   grid-box using all ASTER data from 2000-2010
   Temperature_SDev_Description: Temperature Standard Deviation for each pixel
   on grid-box using all ASTER data from 2000-2010
   NDVI_Mean_Description: Mean NDVI for each pixel on grid-box using all ASTER
   data from 2000-2010
   NDVI_SDev_Description: NDVI Standard Deviation for each pixel on grid-box
   using all ASTER data from 2000-2010
   Land_Water_Map_LWmap_Description: Land Water Map using ASTER visible bands
   Observations_NumObs_Description: Number of values used in computing mean
   and standard deviation for each pixel.
   Geolocation_Latitude_Description: Latitude
   Geolocation_Longitude_Description: Longitude
   ASTER_GDEM_ASTGDEM_Description: ASTER GDEM resampled to NAALSED

   :param ifile: Filename to import

   :returns: Dataset imported
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_ternary(dat, sunfile = None, clippercl = 1.0, clippercu = 1.0, cell = 25.0, alpha = 0.75, piter = iter, showlog = print)

   Create a ternary image, with optional sunshading.

   :param dat: PyGMI Data list.
   :param sunfile: Sunshading band or filename. The default is None.
   :param clippercl: Lower clip percentage for colour bar. The default is 1.
   :param clippercu: Upper clip percentage for colour bar. The default is 1.
   :param cell: Between 1 and 100 - controls sunshade detail. The default is 25.
   :param alpha: How much incident light is reflected (0 to 1). The default is .75.
   :param piter: Progress bar iterable. Default is None.
   :param showlog: Routine to show text messages. The default is print.

   :returns: List of PyGMI data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: set_export_filename(dat, odir, otype = None)

   Set the export filename according to convention.

   Different satellite products have different simplified conventions for
   output filenames to avoid names getting too long.

   :param dat: List of PyGMI data.
   :param odir: Output directory.
   :param otype: Output file type. Default is None.

   :returns: Output file name.
   :rtype: :py:class:`str`


.. py:function:: utm_to_south(dat)

   Make sure all UTM labels are for southern hemisphere.

   :param dat: List of Data

   :returns: List of Data
   :rtype: :py:class:`list` of :py:class:`Data`


