pygmi.pfmod.pfmod
=================

.. py:module:: pygmi.pfmod.pfmod

.. autoapi-nested-parse::

   The main program for the potential field 3D modelling package.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.pfmod.MainWidget


Module Contents
---------------

.. py:class:: MainWidget(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QMainWindow`


   MainWidget - Widget class to call the main interface.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      GUI setup.



   .. py:method:: savemodel()

      Save model.



   .. py:method:: help_docs()

      Help documentation.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.
      :type nodialog: :py:class:`bool`, *optional*

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: data_reset()

      Reset the data.



   .. py:method:: showtext(txt, replacelast = False)

      Show text on the text panel of the main user interface.

      :param txt: Text to display.
      :param replacelast: Whether to replace the last text written. The default is False.



