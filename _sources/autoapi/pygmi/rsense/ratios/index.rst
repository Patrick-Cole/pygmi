pygmi.rsense.ratios
===================

.. py:module:: pygmi.rsense.ratios

.. autoapi-nested-parse::

   Calculate remote sensing ratios and condition indices.



Classes
-------

.. autoapisummary::

   pygmi.rsense.ratios.SatRatios
   pygmi.rsense.ratios.ConditionIndices


Functions
---------

.. autoapisummary::

   pygmi.rsense.ratios.calc_ratios
   pygmi.rsense.ratios.correct_bands
   pygmi.rsense.ratios.correct_EMIT_bands
   pygmi.rsense.ratios.get_aster_list
   pygmi.rsense.ratios.get_EMIT_list
   pygmi.rsense.ratios.get_landsat_list
   pygmi.rsense.ratios.get_sentinel_list
   pygmi.rsense.ratios.get_TCI
   pygmi.rsense.ratios.get_VCI
   pygmi.rsense.ratios.get_VHI
   pygmi.rsense.ratios.landslide_index


Module Contents
---------------

.. py:class:: SatRatios(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to calculate satellite ratios.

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



   .. py:method:: setratios()

      Set the available ratios.

      The ratio definitions are for the ASTER satellite. Band 0 refers to
      an imaginary blue band.




   .. py:method:: invert_selection()

      Invert the selected ratios.



.. py:class:: ConditionIndices(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to calculate satellite condition indices.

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



   .. py:method:: setratios()

      Set the available indices.



   .. py:method:: invert_selection()

      Invert the selected ratios.



   .. py:method:: set_selected_ratios()

      Set the selected ratios.



.. py:function:: calc_ratios(idat, rlist, showlog = print, piter = iter, sensor = None)

   Calculate Band ratios.

   Note that this routine assumes that the ratio you supply is correct for
   your data.

   :param dat: List of PyGMI Data.
   :param rlist: List of strings, containing ratios to calculate..
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.
   :param sensor: The sensor being processed. The default is None.

   :returns: List of PyGMI Data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: correct_bands(rlist, sensor, bfile = None)

   Correct the band designations.

   Ratio formula are defined in terms of ASTER bands. This converts that to
   the target sensor.

   :param rlist: List of input ratios.
   :param sensor: Target sensor.
   :param bfile: Data filename. The default is None.

   :returns: List of converted ratios.
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: correct_EMIT_bands(rlist, dat)

   Correct EMIT band names.

   :param rlist: List of ratios.
   :param dat: List of Data.

   :returns: List of EMIT data bands.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_aster_list(flist)

   Get ASTER files from a file list.

   :param flist: List of filenames.

   :returns: List of filenames.
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: get_EMIT_list(flist)

   Get EMIT files from a file list.

   :param flist: List of filenames.

   :returns: List of filenames.
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: get_landsat_list(flist, sensor = None, allsats = False)

   Get Landsat files from a file list.

   :param flist: List of filenames.
   :param sensor: Landsat satellite sensor, by default None.
   :param allsats: Use all Landsat sensors, by default False.

   :returns: List of filenames.
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: get_sentinel_list(flist)

   Get Sentinel-2 files from a file list.

   :param flist: List of filenames.

   :returns: List of filenames.
   :rtype: :py:class:`list` of :py:class:`str`


.. py:function:: get_TCI(lst)

   Calculate TCI.

   :param lst: List of PyGMI datasets - land surface temperatures.

   :returns: Output TCI datasets.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_VCI(evi, index)

   Calculate VCI.

   :param evi: List of EVI datasets.
   :param index: Index for dataid.

   :returns: Output VCI datasets.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: get_VHI(tci, vci, alpha = 0.5)

   Calculate VHI.

   :param tci: TCI dataset list.
   :param vci: VCI dataset list.
   :param alpha: Weight for proportion of TCI and VCI. The default is 0.5.

   :returns: Output VHI datasets.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: landslide_index(dat, sensor = None, showlog = print, piter = iter)

   Calculate Band ratios.

   Note that this routine assumes that the ratio you supply is correct for
   your data.

   :param dat: List of PyGMI Data.
   :param sensor: The sensor being processed. The default is None.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: Red, green and blue PyGMI Data.
   :rtype: :py:class:`list` of :py:class:`Data`


