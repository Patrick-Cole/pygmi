pygmi.raster.misc
=================

.. py:module:: pygmi.raster.misc

.. autoapi-nested-parse::

   Miscellaneous functions for raster data.



Functions
---------

.. autoapisummary::

   pygmi.raster.misc.aspect2
   pygmi.raster.misc.check_dataid
   pygmi.raster.misc.currentshader
   pygmi.raster.misc.cut_raster
   pygmi.raster.misc.fill_nd_closest
   pygmi.raster.misc.histcomp
   pygmi.raster.misc.histeq
   pygmi.raster.misc.img2rgb
   pygmi.raster.misc.lstack
   pygmi.raster.misc.norm2
   pygmi.raster.misc.norm255


Module Contents
---------------

.. py:function:: aspect2(data)

   Aspect of a dataset.

   :param data: Input data used for the aspect calculation

   :returns: * **adeg** (:py:class:`ndarray`) -- aspect in degrees
             * **dzdx** (:py:class:`ndarray`) -- gradient in x direction
             * **dzdy** (:py:class:`ndarray`) -- gradient in y direction


.. py:function:: check_dataid(out)

   Check dataid for duplicates and renames where necessary.

   :param out: PyGMI raster data.

   :returns: PyGMI raster data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: currentshader(data, cell = 1.0, theta = np.pi / 4.0, phi = -np.pi / 4.0, alpha = 1.0)

   Blinn shader - used for sun shading.

   :param data: Dataset to be shaded.
   :param cell: between 1 and 100 - controls sunshade detail.
   :param theta: sun elevation (also called g in code below)
   :param phi: azimuth
   :param alpha: how much incident light is reflected (0 to 1)

   :returns: array containing the shaded results.
   :rtype: :py:class:`MaskedArray`


.. py:function:: cut_raster(data, ibnd, showlog = print, deepcopy = True)

   Cut a raster dataset.

   :param data: Input PyGMI Dataset
   :param ibnd: shapefile or GeoDataFrame or tuple of bounds used to cut data.
   :param showlog: Function for printing text. The default is print.
   :param deepcopy: Make a copy of the data array before use, by default True.

   :returns: Cut version of Dataset
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: fill_nd_closest(arr)

   Fill array using closest value.

   :param arr: Input array.

   :returns: Filled array.
   :rtype: :py:class:`NDArray`


.. py:function:: histcomp(img, perc = 5.0, uperc = None)

   Histogram Compaction.

   This compacts a % of the outliers in data, allowing for a cleaner, linear
   representation of the data.

   :param img: data to compact
   :param perc: percentage of histogram to clip. If uperc is not None, then this is
                the lower percentage, default is 5.
   :param uperc: upper percentage to clip. If uperc is None, then it is set to the
                 same value as perc, default is None

   :returns: * **img2** (:py:class:`MaskedArray`) -- compacted array
             * **svalue** (:py:class:`float`) -- Start value
             * **evalue** (:py:class:`float`) -- End value


.. py:function:: histeq(img, nbrbins = 32768)

   Histogram Equalization.

   Equalizes the histogram to colours. This allows for seeing as much data as
   possible in the image, at the expense of knowing the real value of the
   data at a point. It bins the data equally - flattening the distribution.

   :param img: input data to be equalised
   :param nbrbins: number of bins to be used in the calculation, default is 32768

   :returns: output data
   :rtype: :py:class:`MaskedArray`


.. py:function:: img2rgb(img, cbar=colormaps['jet'])

   Image to RGB.

   convert image to 4 channel rgba colour image.

   :param img: array to be converted to rgba image.
   :param cbar: colormap to apply to the image, default is jet.
   :type cbar: :py:class:`matplotlib colour map`

   :returns: Output RGBA image.
   :rtype: :py:class:`ndarray`


.. py:function:: lstack(dat, *, piter = ProgressBarText().iter, dxy = None, showlog = print, commonmask = False, masterid = None, nodeepcopy = False, resampling = 'cubic_spline', checkdataid = True)

   Layer stack datasets found in a single PyGMI data object.

   The aim is to ensure that all datasets have the same number of rows and
   columns.

   :param dat: data object which stores datasets
   :param piter: Progress bar iterator. The default is None.
   :param dxy: Cell size. The default is None.
   :param showlog: Display information. The default is print.
   :param commonmask: Create a common mask for all bands. The default is False.
   :param masterid: ID of master dataset. The default is None.
   :param nodeepcopy: Flag to avoid making a copy of the input data, by default False.
   :param resampling: The resampling to be used on output date. The default is 'nearest'.
   :param checkdataid: Check to make sure there are no duplicate data ids. The default is True

   :returns: list of raster data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: norm2(dat, datmin = None, datmax = None)

   Normalise array vector between 0 and 1.

   :param dat: array to be normalised
   :param datmin: data minimum, default is None
   :param datmax: data maximum, default is None

   :returns: normalised array
   :rtype: :py:class:`MaskedArray`


.. py:function:: norm255(dat)

   Normalise array vector between 1 and 255.

   :param dat: array to be normalised.

   :returns: normalised array
   :rtype: :py:class:`ndarray` of :py:class:`8 bit integers`


