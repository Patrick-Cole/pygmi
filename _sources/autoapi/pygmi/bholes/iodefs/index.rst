pygmi.bholes.iodefs
===================

.. py:module:: pygmi.bholes.iodefs

.. autoapi-nested-parse::

   Import borehole data, currently supports Council for Geoscience data.



Classes
-------

.. autoapisummary::

   pygmi.bholes.iodefs.ImportData


Functions
---------

.. autoapisummary::

   pygmi.bholes.iodefs.rename_or_create
   pygmi.bholes.iodefs.get_CGS


Module Contents
---------------

.. py:class:: ImportData(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Import borehole data.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.
      :type nodialog: :py:class:`bool`, *optional*

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: cmb_settext(obj, list_a)

      Set the text in a combobox.



   .. py:method:: fillcombos()

      Load in data and fill combo boxes.



   .. py:method:: get_headfile()

      Get the header filename.



   .. py:method:: get_lithfile()

      Get the lithology filename.



.. py:function:: rename_or_create(df, old_name, new_name, default_value=None)

   Rename or create a column if it does not exist.

   :param df: Input dataframe
   :type df: :py:class:`Pandas DataFrame`
   :param old_name: Old column name
   :type old_name: :py:class:`str`
   :param new_name: New column name
   :type new_name: :py:class:`str`
   :param default_value: Default value for new column, by default None
   :type default_value: :py:class:`any`, *optional*

   :returns: **df** -- Output dataframe.
   :rtype: :py:class:`Pandas DataFrame`


.. py:function:: get_CGS(lithfile, headerfile, boreholeid)

   Borehole Import.

   :param lithfile: Filename to import.
   :type lithfile: :py:class:`str`
   :param headerfile: Filename to import.
                      Filename to import.
   :type headerfile: :py:class:`str`
   :param boreholeid: Column to merge on.
   :type boreholeid: :py:class:`str`

   :returns: **df** -- Pandas dataframe with borehole information.
   :rtype: :py:class:`Pandas DataFrame`


