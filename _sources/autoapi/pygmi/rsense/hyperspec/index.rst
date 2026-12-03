pygmi.rsense.hyperspec
======================

.. py:module:: pygmi.rsense.hyperspec

.. autoapi-nested-parse::

   Hyperspectral interpretation routines.



Classes
-------

.. autoapisummary::

   pygmi.rsense.hyperspec.Graph
   pygmi.rsense.hyperspec.Map
   pygmi.rsense.hyperspec.AnalSpec
   pygmi.rsense.hyperspec.ProcFeatures


Functions
---------

.. autoapisummary::

   pygmi.rsense.hyperspec.calcfeatures
   pygmi.rsense.hyperspec.indexcalc
   pygmi.rsense.hyperspec.fproc
   pygmi.rsense.hyperspec.cubic_calc
   pygmi.rsense.hyperspec.phulljit
   pygmi.rsense.hyperspec.phull
   pygmi.rsense.hyperspec.readsli


Module Contents
---------------

.. py:class:: Graph

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Graph Map widget.


   .. py:method:: compute_spectra()

      Compute the spectra.



.. py:class:: Map

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Graph Map widget.


   .. py:method:: compute_initial_figure()

      Compute initial figure.



.. py:class:: AnalSpec(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Analyse spectra GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: button_press_callback(event)

      Button press callback.

      :param event: Mouse Event.



   .. py:method:: disp_splib()

      Change library spectra for display.



   .. py:method:: export()

      Export displayed spectra.



   .. py:method:: feature_change()

      Change depth marker combo.



   .. py:method:: hull()

      Change whether hull is removed or not.



   .. py:method:: load_splib(checked = False, nofile = True)

      Load ENVI spectral library data.

      :param checked: Set check state of button. Default is False.
      :param nofile: No input filename. The default is True.



   .. py:method:: on_combo()

      On combo.



   .. py:method:: toggle_rgb_view()

      Toggle RGB view and single band view.



   .. py:method:: overlay()

      Change whether to display extra spectrum.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: showtext()

      Show spectrum description in browser.



.. py:class:: ProcFeatures(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to process hyperspectral features.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: product_change()

      Change product combo.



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



.. py:function:: calcfeatures(dat, mineral, feature, ratio, product, *, cryst = None, rfilt = True, piter = iter, showlog = print)

   Calculate feature dataset.

   :param dat: Input PyGMI data.
   :param mineral: Mineral description.
   :param feature: Dictionary containing the hyperspectral features.
   :param ratio: Dictionary containing string definitions of ratios.
   :param product: Final hyperspectral products. Each dictionary value, is a list of
                   features or ratios with thresholds to be combined.
   :param cryst: Crystallinity of the product, if available
   :param rfilt: Flag to decide whether to filter final ratio products less than 1.0
   :param piter: Progress bar iterable. The default is iter.
   :param showlog: Routine to show text messages. The default is print.

   :returns: Output datasets.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: indexcalc(formula, dat)

   Calculate an index using numexpr.

   :param formula: string expression containing index formula.
   :param dat: Dictionary of variables to be used in calculation.

   :returns: **out** -- This can be a masked array.
   :rtype: :py:class:`ndarray` or :py:class:`MaskedArray`


.. py:function:: fproc(fdat, ptmp, dtmp, i1a, i2a, xdat, mtmp)

   Feature process.

   This function finds the minimum value of a feature.

   :param fdat: Feature data
   :param ptmp: Feature wavelengths.
   :param dtmp: Feature depths.
   :param i1a: Start index of feature definition.
   :param i2a: End Index of feature definition.
   :param xdat: Wavelengths of feature definition.
   :param mtmp: Used in crystallinity calculation.

   :returns: * **ptmp** (:py:class:`ndarray`) -- Feature wavelengths.
             * **dtmp** (:py:class:`ndarray`) -- Feature depths.
             * **mtmp** (:py:class:`ndarray`) -- Used in crystallinity calculation.


.. py:function:: cubic_calc(xdat, crem, imin)

   Find minimum of function using an analytic cubic calculation for speed.

   :param xdat: wavelengths - x data.
   :param crem: continuum removed data - y data.
   :param imin: Index for estimated minimum.

   :returns: * **x** (:py:class:`float`) -- wavelength at minimum.
             * **y** (:py:class:`float`) -- y value at minimum.


.. py:function:: phulljit(sample1)

   Hull Calculation.

   This is only here to be called from the jit routines

   :param sample1: Sample to create a hull for.

   :returns: Output hull.
   :rtype: :py:class:`ndarray`


.. py:function:: phull(y)

   Calculate Continuum/hull.

   Based on: https://stackoverflow.com/questions/73382974/how-to-apply-continuum-removal-in-spectral-graph

   :param y: Sample to create a hull for.

   :returns: Output hull.
   :rtype: :py:class:`ndarray`


.. py:function:: readsli(ifile)

   Read an ENVI sli file.

   :param ifile: Input sli spectra file.

   :returns: Dictionary of spectra with wavelengths and reflectances.
   :rtype: :py:class:`dict`


