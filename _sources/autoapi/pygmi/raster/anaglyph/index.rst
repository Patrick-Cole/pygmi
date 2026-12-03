pygmi.raster.anaglyph
=====================

.. py:module:: pygmi.raster.anaglyph

.. autoapi-nested-parse::

   Anaglyph routine.

   This module allows for the creation of anaglyphs - which can then be used for
   feature detection and interpretation.



Classes
-------

.. autoapisummary::

   pygmi.raster.anaglyph.PlotAnaglyph


Functions
---------

.. autoapisummary::

   pygmi.raster.anaglyph.sunshade
   pygmi.raster.anaglyph.anaglyph
   pygmi.raster.anaglyph.rot_and_clean


Module Contents
---------------

.. py:class:: PlotAnaglyph(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Anaglyph GUI Graph Window.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: change_all()

      Update from all combos.



   .. py:method:: change_colors()

      Update colour bar.



   .. py:method:: change_atype()

      Update anaglyph type.



   .. py:method:: change_contours()

      Update contours.



   .. py:method:: change_image()

      Change Image, setting defaults.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.



   .. py:method:: update_contours(data1, scale = 7, rotang = 10)

      Update the contour plot.

      :param data1: raster dataset to be used in contouring.
      :param scale: Scale. The default is 7.
      :param rotang: Rotation in degrees. The default is 10.



   .. py:method:: update_raster(data1, *, scale = 7, rotang = 10, atype = 'dubois', cmap = colormaps['jet'], shade = False)

      Update the raster plot.

      :param data1: Raster dataset to be used in contouring
      :param scale: Scale. The default is 7.
      :param rotang: Rotation in degrees. The default is 10.
      :param atype: Anaglyph type. The default is 'dubois'.
      :param cmap: Matplotlib colormap. The default is jet.
      :param shade: Option to choose sunshading. The default is False.



   .. py:method:: update_colors(doshade = False, cmap = colormaps['jet'], atype = 'dubois')

      Update colors.

      :param doshade: Option to choose sunshading. The default is False.
      :param cmap: Matplotlib colormap. The default is jet.
      :param atype: Anaglyph type. The default is 'dubois'.



   .. py:method:: update_atype(atype = 'dubois')

      Update anaglyph type.

      :param atype: Anaglyph type. The default is 'dubois'.



.. py:function:: sunshade(data, *, azim = -np.pi / 4.0, elev = np.pi / 4.0, alpha = 1, cell = 100, cmap = colormaps['terrain'])

   Perform Sunshading on data.

   :param data: input MxN data to be imaged.
   :param azim: Sun azimuth. The default is -np.pi/4..
   :param elev: Sun elevation. The default is np.pi/4..
   :param alpha: how much incident light is reflected (0 to 1). The default is 1.
   :param cell: between 1 and 100 - controls sunshade detail. The default is 100.
   :param cmap: Matplotlib colormap.

   :returns: Output colour mapped array (MxNx4).
   :rtype: :py:class:`ndarray`


.. py:function:: anaglyph(red, blue, atype = 'dubois')

   Colour Anaglyph.

   :param red: Dataset for red channel.
   :param blue: Dataset for blue channel.
   :param atype: Anaglyph type. The default is 'dubois'.

   :returns: Output dataset.
   :rtype: :py:class:`ndarray`


.. py:function:: rot_and_clean(x, y, z, rotang = 5, rtype = 'red')

   Rotate and clean rotated data for 2d view.

   :param x: X coordinates.
   :param y: Y coordinates.
   :param z: Z coordinates (or data values).
   :param rotang: Rotation angle. The default is 5.
   :param rtype: Rotation type. The default is 'red'.

   :returns: Output data.
   :rtype: :py:class:`ndarray`


