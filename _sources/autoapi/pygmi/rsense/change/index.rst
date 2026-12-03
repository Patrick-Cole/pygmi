pygmi.rsense.change
===================

.. py:module:: pygmi.rsense.change

.. autoapi-nested-parse::

   Calculate change detection indices.



Classes
-------

.. autoapisummary::

   pygmi.rsense.change.CalculateChange


Functions
---------

.. autoapisummary::

   pygmi.rsense.change.calc_change
   pygmi.rsense.change.calc_mean
   pygmi.rsense.change.calc_sam
   pygmi.rsense.change.coefv
   pygmi.rsense.change.imean
   pygmi.rsense.change.match_data
   pygmi.rsense.change.sam
   pygmi.rsense.change.scm
   pygmi.rsense.change.stddev


Module Contents
---------------

.. py:class:: CalculateChange(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to calculate change indices.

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



   .. py:method:: invert_selection()

      Invert the selected indices.



.. py:function:: calc_change(flist, ilist = None, showlog = print, piter = iter)

   Calculate Change Indices.

   :param flist: List of batch file list data.
   :param ilist: List of strings describing index to calculate.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: List of PyGMI Data.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: calc_mean(flist, showlog = print, piter = iter)

   Load data and calculate iterative Mean.

   :param flist: List of batch file data.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: * **meandat** (:py:class:`dictionary` of :py:class:`pygmi.raster.datatypes.Data.`) -- PyGMI Data representing means.
             * **cnt** (:py:class:`dictionary` of :py:class:`ndarrays`) -- Count of values which made up mean.
             * **M** (:py:class:`dictionary` of :py:class:`ndarrays`) -- Variance parameter, where Variance = M/cnt.


.. py:function:: calc_sam(flist, showlog = print, piter = iter)

   Load data and calculate spectral angle between two times.

   :param flist: List of batch file list data.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: PyGMI Data of SAM angles.
   :rtype: :py:class:`pygmi.raster.datatypes.Data`


.. py:function:: coefv(mean, std)

   Calculate coefficient of variation.

   :param mean: numpy array of mean values.
   :param std: numpy array of standard deviation values.

   :returns: Array of coefficient of variation values.
   :rtype: :py:class:`ndarray`


.. py:function:: imean(mean, newdat, cnt = None, M = None)

   Calculate mean and variance parameters.

   :param mean: existing mean values.
   :param newdat: new data to be added to mean..
   :param cnt: cnt of values which made up mean. The default is None.
   :param M: Variance parameter, where Variance = M/cnt. The default is None.

   :returns: * **mean** (:py:class:`ndarray`) -- Updated mean of data.
             * **cnt** (:py:class:`ndarray`) -- Updated cnt of values which made up mean.
             * **M** (:py:class:`ndarray`) -- Updated variance parameter, where Variance = M/cnt.


.. py:function:: match_data(flist, showlog = print, piter = iter)

   Match two datasets.

   This routine also puts the datasets in order of date.

   :param flist: List of batch file list data.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: * **dat1** (:py:class:`list` of :py:class:`Data`) -- First dataset with matched bands only.
             * **dat2** (:py:class:`list` of :py:class:`Data`) -- Second dataset with matched bands only.


.. py:function:: sam(s1, s2)

   Calculate Spectral Angle Mapper (SAM).

   :param s1: Spectrum 1.
   :param s2: Spectrum 2.

   :returns: Output angle.
   :rtype: :py:class:`float`


.. py:function:: scm(s1, s2)

   SCM or MSAM.

   :param s1: Spectrum 1.
   :param s2: Spectrum 2.

   :returns: Output angle.
   :rtype: :py:class:`float`


.. py:function:: stddev(M, cnt)

   Calculate std deviation.

   :param M: Variance parameter, where Variance = M/cnt.
   :param cnt: cnt of values which made up mean.

   :returns: Calculated standard deviation.
   :rtype: :py:class:`ndarray`


