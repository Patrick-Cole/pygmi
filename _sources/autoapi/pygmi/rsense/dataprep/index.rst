pygmi.rsense.dataprep
=====================

.. py:module:: pygmi.rsense.dataprep

.. autoapi-nested-parse::

   Data preparation for satellite data.

   This focuses on routines to either prepare Sentinel 2 data for topographic
   correction, or doing the topographic correction itself.



Classes
-------

.. autoapisummary::

   pygmi.rsense.dataprep.TopoCorrect
   pygmi.rsense.dataprep.Sen2Cor


Functions
---------

.. autoapisummary::

   pygmi.rsense.dataprep.c_correction


Module Contents
---------------

.. py:class:: TopoCorrect(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to calculate topographic correction.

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



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:class:: Sen2Cor(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to calculate atmospheric correction using Sen2Cor.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: get_sdir()

      Get the satellite directory.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: get_sen2cor()

      Get the sen2cor directory.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: c_correction(data, dem, azimuth, zenith, *, showlog = print, piter = iter)

   Calculate C correction.

   :param data: Data to be corrected.
   :param dem: DEM data used in correction.
   :param azimuth: Solar azimuth in degrees.
   :param zenith: Solar zenith in degrees.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: List of c-corrected data arrays.
   :rtype: :py:class:`list` of :py:class:`MaskedArray`


