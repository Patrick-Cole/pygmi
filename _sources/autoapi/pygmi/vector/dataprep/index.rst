pygmi.vector.dataprep
=====================

.. py:module:: pygmi.vector.dataprep

.. autoapi-nested-parse::

   Data preparation for vector data.



Classes
-------

.. autoapisummary::

   pygmi.vector.dataprep.PointCut
   pygmi.vector.dataprep.DataGrid
   pygmi.vector.dataprep.DataReproj
   pygmi.vector.dataprep.Metadata
   pygmi.vector.dataprep.TextFileSplit


Functions
---------

.. autoapisummary::

   pygmi.vector.dataprep.blanking
   pygmi.vector.dataprep.cut_point
   pygmi.vector.dataprep.txtlinecnt
   pygmi.vector.dataprep.filesplit
   pygmi.vector.dataprep.gridxyz
   pygmi.vector.dataprep.gridvolume
   pygmi.vector.dataprep.lltomap
   pygmi.vector.dataprep.maptobounds
   pygmi.vector.dataprep.maptovector
   pygmi.vector.dataprep.quickgrid
   pygmi.vector.dataprep.reprojxy
   pygmi.vector.dataprep.xy_to_r
   pygmi.vector.dataprep.fast_sort


Module Contents
---------------

.. py:class:: PointCut(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to cut data using shapefiles.

   This class cuts point datasets using a boundary defined by a polygon
   shapefile.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:class:: DataGrid(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to grid point data.

   This class grids point data using a nearest neighbourhood technique.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: dxy_change()

      When dxy is changed on the interface, this updates rows and columns.



   .. py:method:: grid_method_change()

      When grid method is changed, this updated hidden controls.



   .. py:method:: grid_type_change()

      Check whether section is checked.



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

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:class:: DataReproj(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to reproject vector data.

   This class reprojects datasets using the GeoPandas routines.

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



.. py:class:: Metadata(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   GUI to display and edit vector metadata.

   This class allows the editing of the metadata for a vector dataset using a GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: acceptall()

      Accept option.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



.. py:class:: TextFileSplit(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to split a text file into smaller text files.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: change_method()

      Update fields when method changes.



   .. py:method:: get_ifile()

      Get input file information.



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



.. py:function:: blanking(gdat, x, y, bdist, extent, dxy, nullvalue)

   Blanks area further than a defined number of cells from input data.

   :param gdat: Grid data to blank.
   :param x: X coordinates.
   :param y: Y coordinates.
   :param bdist: Blanking distance in units for cell.
   :param extent: Extent of grid.
   :param dxy: Cell size.
   :param nullvalue: Null or nodata value.

   :returns: Masked output array.
   :rtype: :py:class:`ndarray`


.. py:function:: cut_point(data, ifile, showlog = print)

   Cut a point dataset using a shapefile.

   :param data: GeoPandas GeoDataFrame
   :param ifile: Shapefile used to cut data
   :param showlog: Display information. The default is print.

   :returns: GeoPandas GeoDataFrame
   :rtype: :py:class:`GeoDataFrame`


.. py:function:: txtlinecnt(filename)

   Count lines in text file.

   :param filename: Filename of text file.

   :returns: Total number of lines in a file.
   :rtype: :py:class:`int`


.. py:function:: filesplit(ifile, num, mode = 'bytes', showlog = print, piter = ProgressBarText().iter)

   Split an input file into a number of output files.

   :param ifile: Input filename.
   :param num: Number of bytes or lines to split by.
   :param mode: Can be 'bytes', 'files' or 'lines'. The default is 'bytes'.
   :param showlog: Display information. The default is print.
   :param piter: Progress iterator. The default is None.


.. py:function:: gridxyz(x, y, z, dxy, *, nullvalue = 1e+20, method = 'Nearest Neighbour', bdist = 4.0, showlog = print)

   Grid xyz data.

   :param x: X coordinate values.
   :param y: Y coordinate values.
   :param z: Z or data values.
   :param dxy: Grid cell size, in distance units.
   :param nullvalue: null or nodata value. The default is 1e+20.
   :param method: Gridding method. The default is 'Nearest Neighbour'.
   :param bdist: Blanking distance. The default is 4.0.
   :param showlog: Display information. The default is print.

   :returns: Output raster dataset.
   :rtype: :py:class:`Data`


.. py:function:: gridvolume(x, y, z, val, dxy, *, dat = None, showlog = print)

   Grid volume data.

   :param x: X coordinate values.
   :param y: Y coordinate values.
   :param z: Z coordinate values.
   :param val: Data values.
   :param dxy: Grid cell size, in distance units.
   :param dat: DEM data used to constrain surface. The default is None.
   :param showlog: Display information. The default is print.

   :returns: Output raster dataset.
   :rtype: :py:class:`VoxModel`


.. py:function:: lltomap(lat, lon)

   Convert a latitude and longitude to a 1:50,000 map sheet name.

   :param lat: Latitude.
   :param lon: Longitude.

   :returns: Map sheet number.
   :rtype: :py:class:`str`


.. py:function:: maptobounds(mapsheet, crs_to = None, showlog = print)

   Convert a South African map sheet name to bounds.

   :param mapsheet: Map sheet number. Four numbers and up to two letters denoting NE corner
                    in latitude and longitude and quadrants (A to D). Eg, 2928AB is
                    latitude 29, longitude 28, quadrant B of quadrant A.
   :param crs_to: Destination projection. The default is None.
   :param showlog: Display information. The default is print.

   :returns: Output bounds, defined as (xmin, ymin, xmax, ymax).
   :rtype: :py:class:`tuple` of :py:class:`float`


.. py:function:: maptovector(maplist)

   Create a vector layer from map numbers.

   :param maplist: List of strings containing map sheet numbers.

   :returns: GeoPandas GeoDataFrame
   :rtype: :py:class:`GeoDataFrame`


.. py:function:: quickgrid(x, y, z, dxy, *, numits = 4, showlog = print)

   Do a quick grid.

   :param x: Array of x coordinates
   :param y: Array of y coordinates
   :param z: Array of z values - this is the column being gridded
   :param dxy: Cell size for the grid, in both the x and y direction.
   :param numits: Number of iterations. By default its 4. If this is negative, a maximum
                  will be calculated and used.
   :param showlog: Routine to show text messages. The default is print.

   :returns: M x N array of z values
   :rtype: :py:class:`MaskedArray`


.. py:function:: reprojxy(x, y, iwkt, owkt, showlog = print)

   Reproject x and y coordinates.

   :param x: X coordinates
   :param y: Y coordinates
   :param iwkt: Input wkt description or EPSG code (int) or CRS
   :param owkt: Output wkt description or EPSG code (int) or CRS
   :param showlog: Routine to show text messages. The default is print.

   :returns: * **xout** (:py:class:`ndarray` or :py:obj:`None`) -- X coordinates.
             * **yout** (:py:class:`ndarray` or :py:obj:`None`) -- Y coordinates.


.. py:function:: xy_to_r(x, y, piter = iter)

   Convert x an y values on a section to r.

   This will take into account r being reset for each depth.

   :param x: X coordinates
   :param y: Y coordinates
   :param piter: Progress bar iterable, default is iter.

   :returns: r coordinates.
   :rtype: :py:class:`ndarray`


.. py:function:: fast_sort(pointsin, piter = iter)

   Fast sort of coordinate pairs.

   :param pointsin: Coordinates.
   :param piter: Progress bar iterable, default is iter.

   :returns: Sorted coordinates.
   :rtype: :py:class:`list`


