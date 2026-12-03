pygmi.rsense.landsat_composite
==============================

.. py:module:: pygmi.rsense.landsat_composite

.. autoapi-nested-parse::

   Calculate Landsat composite scenes.



Classes
-------

.. autoapisummary::

   pygmi.rsense.landsat_composite.LandsatComposite


Functions
---------

.. autoapisummary::

   pygmi.rsense.landsat_composite.composite
   pygmi.rsense.landsat_composite.import_and_score


Module Contents
---------------

.. py:class:: LandsatComposite(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Landsat Composite Interface.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: idir

      Input directory.

      :type: :py:class:`str`


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: get_idir()

      Get the input directory.



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: composite(idir, dreq = 10, mean = None, showlog = print, piter = ProgressBarText().iter)

   Create a Landsat composite.

   :param idir: Input directory.
   :param dreq: Distance to cloud in pixels. The default is 10.
   :param mean: The mean or target day. If not specified, it is calculated
                automatically. The default is None.
   :param showlog: Function for printing text. The default is print.
   :param piter: Progress bar iterable. The default is None.

   :returns: List of PyGMI Data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: import_and_score(ifile, dreq, mean, std, *, showlog = print, piter = ProgressBarText().iter)

   Import data and score it.

   :param ifile: Input filename.
   :param dreq: Distance to cloud in pixels. The default is 10.
   :param mean: The mean or target day.
   :param std: The standard deviation of all days.
   :param showlog: Function for printing text. The default is print.
   :param piter: Progress bar iterable. The default is None.

   :returns: Dictionary of bands imported.
   :rtype: :py:class:`dict`


