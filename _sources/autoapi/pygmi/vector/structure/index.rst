pygmi.vector.structure
======================

.. py:module:: pygmi.vector.structure

.. autoapi-nested-parse::

   Structure complexity routines.



Classes
-------

.. autoapisummary::

   pygmi.vector.structure.StructComp


Functions
---------

.. autoapisummary::

   pygmi.vector.structure.extendlines
   pygmi.vector.structure.feature_intersection_density
   pygmi.vector.structure.feature_orientation_diversity
   pygmi.vector.structure.feature_circular_stats
   pygmi.vector.structure.feature_fracdim
   pygmi.vector.structure.fractal_dimension
   pygmi.vector.structure.linesplit
   pygmi.vector.structure.segments_to_angles


Module Contents
---------------

.. py:class:: StructComp(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI for structure complexity.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: method_change()

      When method is changed, this updated hidden controls.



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



.. py:function:: extendlines(gdf, length = 500.0, piter = iter)

   Extent lines from GeoPandas dataframe.

   :param gdf: A dataframe containing LINESTRINGs.
   :param length: distance in metres to extend the line on either side. The default is
                  500.
   :param piter: Progressbar iterable. The default is iter.

   :returns: A dataframe containing extended LINESTRINGs.
   :rtype: :py:class:`GeoDataFrame`


.. py:function:: feature_intersection_density(gdf, dxy, var, extend = 500.0, piter = iter)

   Feature intersection density.

   :param gdf: GeoDataframe of linear features.
   :param dxy: Raster cell size
   :param var: Variance.
   :param extend: Distance to extend linear features. The default is 500.
   :param piter: Progressbar iterable. The default is iter.

   :returns: * **geom2** (:py:class:`GeoDataFrame`) -- New geometry with intersection points.
             * **dat** (:py:class:`Data`) -- Output feature intersection density raster data


.. py:function:: feature_orientation_diversity(gdf, dxy, wsize = 3, piter = iter)

   Feature orientation diversity.

   :param gdf: GeoDataframe of linear features.
   :param dxy: Raster cell size
   :param wsize: Window size (must be odd). The default is 3.
   :param piter: Progressbar iterable. The default is iter.

   :returns: Output feature orientation diversity raster data
   :rtype: :py:class:`Data`


.. py:function:: feature_circular_stats(gdf, dxy, wsize = 3, piter = iter)

   Feature circular variance.

   :param gdf: GeoDataframe of linear features.
   :param dxy: Raster cell size
   :param wsize: Window size (must be odd). The default is 3.
   :param piter: Progressbar iterable. The default is iter.

   :returns: * **vdat** (:py:class:`Data`) -- Output circular variance raster data.
             * **ddat** (:py:class:`Data`) -- Output circular dispersion raster data.


.. py:function:: feature_fracdim(gdf, dxy, wsize = 21, piter = iter)

   Feature fractal dimension.

   :param gdf: GeoDataframe of linear features.
   :param dxy: Raster cell size
   :param wsize: Window size (must be odd). The default is 21.
   :param piter: Progressbar iterable. The default is iter.

   :returns: Output raster data
   :rtype: :py:class:`Data`


.. py:function:: fractal_dimension(warray, max_box_size = None, min_box_size = 1, n_samples = 20, n_offsets = 0)

   Calculate the fractal dimension of a 3D numpy array.

   From: https://github.com/ChatzigeorgiouGroup/FractalDimension

   :param warray: The array to calculate the fractal dimension of.
   :param max_box_size: The largest box size, given as the power of 2 so that 2**max_box_size
                        gives the side length of the largest box. The default is None.
   :param min_box_size: The smallest box size, given as the power of 2 so that 2**min_box_size
                        gives the side length of the smallest box. The default is 1.
   :param n_samples: Number of scales to measure over. The default is 20.
   :param n_offsets: Number of offsets to search over to find the smallest set N(s) to
                     cover all voxels>0. The default is 0.

   :returns: Fractal dimension
   :rtype: :py:class:`float`


.. py:function:: linesplit(curve)

   Split LineString into segments.

   :param curve: LineString to be split.

   :returns: Output segments.
   :rtype: :py:class:`list`


.. py:function:: segments_to_angles(gdf, piter = iter)

   Get line segment angles.

   :param gdf: GeoDataFrame with line segments.
   :param piter: Progressbar iterable.

   :returns: GeoDataFrame with angles added.
   :rtype: :py:class:`GeoDataFrame`


