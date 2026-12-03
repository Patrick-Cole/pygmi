pygmi.raster.normalisation
==========================

.. py:module:: pygmi.raster.normalisation

.. autoapi-nested-parse::

   Raster normalisation routine.



Classes
-------

.. autoapisummary::

   pygmi.raster.normalisation.Normalisation


Functions
---------

.. autoapisummary::

   pygmi.raster.normalisation.datacommon
   pygmi.raster.normalisation.norm


Module Contents
---------------

.. py:class:: Normalisation(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Class Normalisation GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: datacommon(data, tmp1, tmp2)

   Variables used in the process routine.

   :param data: PyGMI raster dataset.
   :param tmp1: Parameter 1. Can be min, mean or median of the data.
   :param tmp2: Parameter 2. Can be range, std, or Median Absolute Deviation (MAD) of
                the data.

   :returns: * **data** (:py:class:`Data`) -- PyGMI raster dataset.
             * **transform** (:py:class:`ndarray.`) -- Transformation applied to data.


.. py:function:: norm(data, ntype)

   Normalise data.

   :param data: PyGMI Data in a list.
   :param ntype: Normalisation type.Can be 'interval', 'mean', 'median' or '8bit'.

   :returns: PyGMI Data in a list.
   :rtype: :py:class:`list` of :py:class:`Data`


