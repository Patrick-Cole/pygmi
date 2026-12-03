pygmi.vector.equation_editor
============================

.. py:module:: pygmi.vector.equation_editor

.. autoapi-nested-parse::

   Equation editor for vector data.



Classes
-------

.. autoapisummary::

   pygmi.vector.equation_editor.EquationEditor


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

   .. attribute:: bands

      Dictionary of bands


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: combo()

      Update combo information.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.
      :type nodialog: :py:class:`bool`, *optional*

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



