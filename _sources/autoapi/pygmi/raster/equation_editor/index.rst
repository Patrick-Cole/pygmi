pygmi.raster.equation_editor
============================

.. py:module:: pygmi.raster.equation_editor

.. autoapi-nested-parse::

   Equation editor for raster data.



Classes
-------

.. autoapisummary::

   pygmi.raster.equation_editor.EquationEditor


Functions
---------

.. autoapisummary::

   pygmi.raster.equation_editor.eqedit
   pygmi.raster.equation_editor.eq_fix
   pygmi.raster.equation_editor.hmode
   pygmi.raster.equation_editor.mosaic
   pygmi.raster.equation_editor.mean
   pygmi.raster.equation_editor.detrend
   pygmi.raster.equation_editor.std


Module Contents
---------------

.. py:class:: EquationEditor(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Equation Editor.

   This class allows the input of equations using raster datasets as
   variables. This is commonly done in remote sensing applications, where
   there is a requirement for band ratioing etc. It uses the numexpr library.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: equation

      String with the equation in it

      :type: :py:class:`str`

   .. attribute:: bands

      Dictionary of bands

      :type: :py:class:`dictionary`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: combo()

      Update combo information.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: eqedit(data, equation, dtype = 'auto', showlog = print, piter = iter)

   Use equations on raster data.

   :param data: List of PyGMI raster data.
   :param equation: Equation to compute.
   :param dtype: The data type of the output dataset. The default is 'auto'.
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterable. The default is iter.

   :returns: List of PyGMI raster data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: eq_fix(indata, equation, showlog = print)

   Corrects names in equation to variable names.

   :param indata: PyGMI raster dataset.
   :param equation: Equation to fix.
   :param showlog: Show information using a function. The default is print.

   :returns: Corrected equation.
   :rtype: :py:class:`str`


.. py:function:: hmode(data)

   Use a histogram to generate a fast mode estimate.

   :param list: List of values to generate the mode from.

   :returns: Mode value.
   :rtype: :py:class:`float`


.. py:function:: mosaic(eq, localdict)

   Mosaics data into a single band dataset.

   :param eq: Equation with mosaic command.
   :param localdict: Dictionary of data.

   :returns: Output array.
   :rtype: :py:class:`MaskedArray`


.. py:function:: mean(eq, localdict)

   Get mean pixel value of all input bands.

   :param eq: Equation with std command.
   :param localdict: Dictionary of data.

   :returns: Output array.
   :rtype: :py:class:`MaskedArray`


.. py:function:: detrend(eq, localdict)

   Get mean pixel value of all input bands.

   :param eq: Equation with std command.
   :param localdict: Dictionary of data.

   :returns: Output array.
   :rtype: :py:class:`MaskedArray`


.. py:function:: std(eq, localdict)

   Get standard deviation pixel value of all input bands.

   :param eq: Equation with std command.
   :param localdict: Dictionary of data.

   :returns: Output array.
   :rtype: :py:class:`MaskedArray`


