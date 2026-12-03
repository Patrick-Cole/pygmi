pygmi.raster.ginterp
====================

.. py:module:: pygmi.raster.ginterp

.. autoapi-nested-parse::

   Raster data display.

   This is the raster data display module.  This module allows for the
   display of raster data in a variety of modes, as well as the export of that
   display to GeoTIFF format.

   Currently the following is supported
    * Pseudo Colour - data mapped to a colour map
    * Contours with solid contours
    * RGB ternary images
    * CMYK ternary images
    * Sun shaded or hill shaded images

   It can be very effectively used in conjunction with a GIS package which
   supports GeoTIFF files.



Classes
-------

.. autoapisummary::

   pygmi.raster.ginterp.MyMplCanvas
   pygmi.raster.ginterp.MySunCanvas
   pygmi.raster.ginterp.PlotInterp


Module Contents
---------------

.. py:class:: MyMplCanvas

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.

   .. attribute:: htype

      String indicating the histogram stretch to apply to the data

      :type: :py:class:`str`

   .. attribute:: cbar

      Colour map to be used for pseudo colour bars

      :type: :py:class:`matplotlib colour map`

   .. attribute:: data

      List of PyGMI raster data objects - used for colour images

      :type: :py:class:`list` of :py:class:`Data`

   .. attribute:: sdata

      List of PyGMI raster data objects - used for shaded images

      :type: :py:class:`list` of :py:class:`Data`

   .. attribute:: gmode

      String containing the graphics mode - Contour, Ternary, Sunshade,
      Single Colour Map.

      :type: :py:class:`str`

   .. attribute:: argb

      List of matplotlib subplots. There are up to three.

      :type: :py:class:`list`

   .. attribute:: hhist

      Matplotlib hist associated with argb

      :type: :py:class:`list`

   .. attribute:: hband

      List of strings containing the band names to be used.

      :type: :py:class:`list`

   .. attribute:: htxt

      List of strings associated with hhist, denoting a raster value (where
      mouse is currently hovering over on image)

      :type: :py:class:`list`

   .. attribute:: image

      Imshow instance - this is the primary way of displaying an image.

      :type: :py:class:`imshow`

   .. attribute:: cnt

      Contour instance - used for the contour image

      :type: :py:class:`matplotlib contour`

   .. attribute:: cntf

      Contourf instance - used for the contour image

      :type: :py:class:`matplotlib contourf`

   .. attribute:: background

      Image bounding box - used in blitting

      :type: :py:class:`matplotlib bounding box`

   .. attribute:: bbox_hist_red

      Red histogram bounding box

      :type: :py:class:`matplotlib bounding box`

   .. attribute:: bbox_hist_green

      Green histogram bounding box

      :type: :py:class:`matplotlib bounding box`

   .. attribute:: bbox_hist_blue

      Blue histogram bounding box

      :type: :py:class:`matplotlib bounding box`

   .. attribute:: axes

      Axes for the plot

      :type: :py:class:`matplotlib axes`

   .. attribute:: pinit

      Calculated with aspect - used in sunshading

      :type: :py:class:`numpy array`

   .. attribute:: qinit

      Calculated with aspect - used in sunshading

      :type: :py:class:`numpy array`

   .. attribute:: phi

      Azimuth (sunshading)

      :type: :py:class:`float`

   .. attribute:: theta

      Sun elevation (sunshading)

      :type: :py:class:`float`

   .. attribute:: cell

      between 1 and 100 - controls sunshade detail.

      :type: :py:class:`float`

   .. attribute:: alpha

      How much incident light is reflected (0 to 1)

      :type: :py:class:`float`

   .. attribute:: kval

      k value for CMYK mode

      :type: :py:class:`float`


   .. py:method:: revent(event)

      Resize event.

      :param event: Resize event.



   .. py:method:: init_graph(interp='auto')

      Initialize the graph.



   .. py:method:: move(event)

      Mouse is moving over canvas.

      :param event: Mouse event.
      :type event: :py:class:`MouseEvent`



   .. py:method:: update_contour()

      Update contours.



   .. py:method:: update_graph()

      Update plot.



   .. py:method:: update_hist_rgb(zval)

      Update the rgb histograms.

      :param zval: Data values.

      :returns: List of bin numbers.
      :rtype: :py:class:`list`



   .. py:method:: update_hist_single(zval = None, hno = 0)

      Update the colour on a single histogram.

      :param zval: Data value.
      :param hno: Histogram number. The default is 0.

      :returns: Number of bins.
      :rtype: :py:class:`int`



   .. py:method:: update_hist_text(hst, zval)

      Update the value on the histogram.

      :param hst: Histogram.
      :param zval: Data value.



   .. py:method:: update_rgb()

      Update the RGB Ternary Map.



   .. py:method:: update_single_color_map()

      Update the single colour map.



   .. py:method:: update_shade()

      Update sun shade plot.



   .. py:method:: update_shade_plot()

      Update shade plot for export.

      :returns: Sunshader data, or 1 if nor sun shading.
      :rtype: :py:class:`ndarray` or :py:class:`int`



.. py:class:: MySunCanvas

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Canvas widget for the sunshading tool.


   .. py:method:: init_graph()

      Initialise graph.



.. py:class:: PlotInterp(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   The primary GUI class for the raster data interpretation module.

   The main interface is set up from here, as well as monitoring of the mouse
   over the sunshading.

   The PlotInterp class allows for the display of raster data in a variety of
   modes, as well as the export of that display to GeoTIFF format.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: self.mmc

      Main canvas containing the image.

      :type: :py:class:`MyMplCanvas`

   .. attribute:: self.msc

      Small canvas containing the sunshading control.

      :type: :py:class:`MySunCanvas`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: change_allclip()

      Change all clip percentages to the current one.



   .. py:method:: change_blue()

      Change the blue or third display band.



   .. py:method:: change_cbar()

      Change the colour map for the colour bar.



   .. py:method:: change_clipband()

      Change the clip percentage band.



   .. py:method:: change_dtype()

      Change display type.



   .. py:method:: change_interp()

      Change the interpolation method.



   .. py:method:: change_green()

      Change the green or second band.



   .. py:method:: change_htype()

      Change the histogram stretch to apply to the normal data.



   .. py:method:: change_kval()

      Change the CMYK K value.



   .. py:method:: change_lclip()

      Change the linear clip percentage.



   .. py:method:: change_red()

      Change the red or first band.



   .. py:method:: change_sun()

      Change the sunshade band.



   .. py:method:: change_sun_checkbox()

      Use when sunshading checkbox is clicked.



   .. py:method:: change_sunsliders()

      Change the sun shading sliders.



   .. py:method:: data_init()

      Initialise Data.

      Entry point into routine. This entry point exists for the case where data must
      be initialised before entering at the standard 'settings' sub module.




   .. py:method:: set_minmax()

      Get minimum and maximum of histogram band.



   .. py:method:: move(event)

      Move event is used to track changes to the sunshading.

      :param event: Mouse event.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: save_png()

      Save image as a PNG.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: save_img()

      Save image as a GeoTIFF.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



