pygmi.pfmod.pfmod_prof
======================

.. py:module:: pygmi.pfmod.pfmod_prof

.. autoapi-nested-parse::

   Profile display routines for 3D modelling.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.pfmod_prof.RangedCopy
   pygmi.pfmod.pfmod_prof.ProfileDisplay
   pygmi.pfmod.pfmod_prof.MyMplCanvas
   pygmi.pfmod.pfmod_prof.MySlider
   pygmi.pfmod.pfmod_prof.LithBound
   pygmi.pfmod.pfmod_prof.PlotScale
   pygmi.pfmod.pfmod_prof.MyToolbar
   pygmi.pfmod.pfmod_prof.GaugeWidget
   pygmi.pfmod.pfmod_prof.ImportPicture


Functions
---------

.. autoapisummary::

   pygmi.pfmod.pfmod_prof.gridmatch2
   pygmi.pfmod.pfmod_prof.rotate2d


Module Contents
---------------

.. py:class:: RangedCopy(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Class to call up a dialog for ranged copying.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: target_update()

      Update target.



.. py:class:: ProfileDisplay(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QWidget`


   Widget class to call the main interface.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: cprof_add()

      Add new custom profile.



   .. py:method:: cprof_del()

      Delete current custom profile.



   .. py:method:: proftype_changed()

      Profile type changed.



   .. py:method:: custom_prof_limits(curprof = None)

      Calculate custom profile limits.

      :param curprof: Current profile. The default is None.



   .. py:method:: hcprofnum()

      Change a profile from a horizontal slider.



   .. py:method:: scprofnum()

      Change a profile from a spinbox.



   .. py:method:: borehole_import()

      Import borehole data.



   .. py:method:: calculate_dip()

      Calculate dip.



   .. py:method:: export_csv()

      Export profile to csv.



   .. py:method:: lbound()

      Insert a lithological boundary.



   .. py:method:: rcopy()

      Do a ranged copy on a profile.



   .. py:method:: rcopy_layer(rcopy)

      Do a ranged copy on a layer.

      :param rcopy: Handle of ranged copy GUI.



   .. py:method:: rcopy_prof(rcopy)

      Ranged copy on a profile.

      :param rcopy: Handle to RangedCopy GUI.



   .. py:method:: change_defs()

      Change definitions.



   .. py:method:: get_model()

      Get model slice.



   .. py:method:: hprofnum()

      Change a profile from a horizontal slider.



   .. py:method:: pic_sideview()

      Horizontal slider for picture opacity.

      Change the opacity of profile and overlain picture.





   .. py:method:: plot_scale()

      Plot scale.



   .. py:method:: setwidth(width)

      Set the width of the edits on the profile view.

      :param width: Edit width.



   .. py:method:: sprofnum()

      Routine to change a profile from spinbox.



   .. py:method:: hlayer()

      Horizontal slider to change the layer.



   .. py:method:: pic_overview()

      Horizontal slider to change picture opacity.



   .. py:method:: pic_overview2()

      Horizontal slider to change picture opacity.



   .. py:method:: slayer()

      Change model layer.



   .. py:method:: calc_prof_limits(curprof = None)

      Calculate profile limits.

      :param curprof: Current profile number. The default is None.



   .. py:method:: prof_dir(slide = True)

      Profile direction.

      :param slide: Flag to redraw entire plot, or just update. The default is True.



   .. py:method:: sprofdir()

      Profile direction spinbox.



   .. py:method:: update_combo_overview(curtext = None)

      Update the overview combo.

      :param curtext: Current text in combo. Default is None.



   .. py:method:: update_plot(slide = False)

      Update the profile on the model view.

      :param slide: Flag to redraw entire plot, or just update. The default is False.



   .. py:method:: activate()

      Entry point.



.. py:class:: MyMplCanvas(parent=None)

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: button_press(event)

      Button press event.

      :param event: Event variable.



   .. py:method:: button_release(event)

      Button release event.

      :param event: Unused.



   .. py:method:: move(event)

      Mouse move event.

      :param event: Event variable.



   .. py:method:: dip(event)

      Calculate dip event.

      :param event: Event variable.



   .. py:method:: set_mdata(xdata, ydata, mdata)

      Routine to 'draw' the line on mdata.

      xdata and ydata are the cursor centre coordinates.

      :param xdata: X data.
      :param ydata: Y data.
      :param mdata: Model array.



   .. py:method:: luttodat(dat)

      LUT to dat grid.

      :param dat: Input data.

      :returns: dat grid.
      :rtype: :py:class:`ndarray`



   .. py:method:: on_resize(event)

      Resize event.

      Used to make sure tight_layout happens on startup.

      :param event: Unused.



   .. py:method:: init_grid(dat, dat2 = None, opac = 0.0)

      Initialise grid.

      :param dat: Raster dataset.
      :param dat2: PyGMI raster dataset. The default is None.
      :param opac: Opacity between 0 and 100. The default is 0.0.



   .. py:method:: init_grid_top(dat2 = None, opac = 100.0)

      Initialise top grid.

      :param dat2: Combobox text. The default is None.
      :param opac: Opacity between 0 and 100. The default is 100.0.



   .. py:method:: slide_grid(dat, dat2 = None, opac = None)

      Slide grid.

      :param dat: Raster data array.
      :param dat2: Raster data array. The default is None.
      :param opac: Opacity between 0 and 100. The default is None.



   .. py:method:: slide_grid_top(opac = None)

      Slide top grid.

      :param opac: Opacity between 0 and 100. The default is None.



   .. py:method:: update_line()

      Update the line position.



   .. py:method:: update_line_top()

      Update the top line position.



   .. py:method:: init_plot(xdat, dat, extent, xdat2 = None, dat2 = None)

      Initialise profile line plot.

      :param xdat: X coordinates.
      :param dat: Data values.
      :param extent: Extent list.
      :param xdat2: X coordinates. The default is None.
      :param dat2: Data values. The default is None.



   .. py:method:: slide_plot(xdat, dat, xdat2 = None, dat2 = None)

      Slide plot.

      :param xdat: X coordinates.
      :param dat: Data values.
      :param xdat2: X coordinates. The default is None.
      :param dat2: Data values. The default is None.



.. py:class:: MySlider(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QSlider`


   My Slider.

   Custom class which allows clicking on a horizontal slider bar with slider
   moving to click in a single step.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: mousePressEvent(event)

      Mouse press event.

      :param event: Event variable.



   .. py:method:: mouseMoveEvent(event)

      Mouse move event.

      Jump to pointer position while moving.

      :param event: Event variable.



.. py:class:: LithBound(parent, lmod)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Class to call up a dialog for lithological boundary.

   :param parent: Reference to parent.
   :param lmod: Reference to the lithology model.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: get_lith()

      Get lithology.

      :returns: * **lithlower** (:py:class:`int`) -- Lower lithology index.
                * **lithupper** (:py:class:`int`) -- Upper lithology index.



.. py:class:: PlotScale(parent, lmod)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Class to call up a dialog for plot axis scale.

   :param parent: Reference to the parent routine. The default is None.
   :param lmod: Reference to the lithology model.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: custom()

      Set custom radiobutton when limits are changed.



.. py:class:: MyToolbar(parent=None)

   Bases: :py:obj:`matplotlib.backends.backend_qt.NavigationToolbar2QT`


   Custom Matplotlib toolbar.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: dip()

      Calculate dip.



   .. py:method:: axis_scale()

      Axis scale.



   .. py:method:: b_logs()

      Borehole logs.



   .. py:method:: mag_profile()

      View magnetic profile.



   .. py:method:: grv_profile()

      View gravity profile.



.. py:class:: GaugeWidget(*args, **kwargs)

   Bases: :py:obj:`PySide6.QtWidgets.QDial`


   Gauge widget.


   .. py:method:: paintEvent(event)

      Paint event.

      :param event: Event variable.



.. py:class:: ImportPicture(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Import Picture dialog.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: get_filename()

      Get filename of picture.



   .. py:method:: getcoords()

      Get coordinates.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: Current line if successful, None, otherwise.
      :rtype: :py:class:`int` or :py:obj:`None`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: gridmatch2(cgrv, rgrv)

   Grid match.

   Matches the rows and columns of the second grid to the first grid.

   :param cgrv: Raster dataset.
   :type cgrv: :py:class:`pygmi.raster.datatypes.Data.`
   :param rgrv: Raster dataset.
   :type rgrv: :py:class:`pygmi.raster.datatypes.Data`

   :returns: Output data.
   :rtype: :py:class:`numpy array`


.. py:function:: rotate2d(pts, cntr, ang = np.pi / 4)

   Rotate 2D.

   Rotates points(nx2) about center cntr(2) by angle ang(1) in radians.

   :param pts: Points to rotate.
   :param cntr: Center of rotation.
   :param ang: Angle to rotate in radians. The default is np.pi/4.

   :returns: Rotated points.
   :rtype: :py:class:`ndarray`


