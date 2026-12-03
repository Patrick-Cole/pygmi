pygmi.rsense.transforms
=======================

.. py:module:: pygmi.rsense.transforms

.. autoapi-nested-parse::

   Transforms such as PCA and MNF.



Classes
-------

.. autoapisummary::

   pygmi.rsense.transforms.MNF
   pygmi.rsense.transforms.PCA


Functions
---------

.. autoapisummary::

   pygmi.rsense.transforms.get_noise
   pygmi.rsense.transforms.mnf_calc
   pygmi.rsense.transforms.pca_calc
   pygmi.rsense.transforms.pca_calc_fitlist
   pygmi.rsense.transforms.blockwise_cov
   pygmi.rsense.transforms.blockwise_dot
   pygmi.rsense.transforms.standardise_signs


Module Contents
---------------

.. py:class:: MNF(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to perform MNF transform.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: changeoutput()

      Change the interface to reflect whether full calculation is needed.



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:class:: PCA(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   GUI to perform PCA transform.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: changeoutput()

      Change the interface to reflect whether full calculation is needed.



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: acceptall()

      Accept option.

      Updates self.outdata, which is used as input to other modules.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



.. py:function:: get_noise(x2d, mask, noisetype = '', piter = iter)

   Calculate noise dataset from original data.

   :param x2d: Input array, of dimension (MxNxChannels).
   :type x2d: :py:class:`numpy array`
   :param mask: mask of dimension (MxN).
   :type mask: :py:class:`numpy array`
   :param noisetype: Noise type to calculate. Can be 'diagonal', 'hv average' or ''.
                     The default is ''.
   :type noisetype: :py:class:`str`, *optional*
   :param piter: Iteration function, used for progress bars. The default is iter.
   :type piter: :py:class:`function`, *optional*

   :returns: W array.
   :rtype: :py:class:`ndarray`


.. py:function:: mnf_calc(idat, *, ncmps = None, noisetxt = 'hv average', showlog = print, piter = iter, fwdonly = True)

   MNF Calculation.

   :param idat: List of PyGMI Data.
   :param ncmps: Number of components to use for filtering. The default is None
                 (meaning all).
   :param noisetxt: Noise type. Can be 'diagonal', 'hv average' or 'quad'. The default is
                    'hv average'.
   :param showlog: Function for printing text. The default is print.
   :param piter: Iteration function, used for progress bars. The default is iter.
   :param fwdonly: Option to perform forward calculation only. The default is True.

   :returns: * **odata** (:py:class:`list` of :py:class:`Data`) -- Output list of PyGMI Data. Can be forward or inverse transformed data.
             * **ev** (:py:class:`ndarray`) -- Explained variance, from PCA.


.. py:function:: pca_calc(idat, ncmps = None, showlog = print, piter = iter, fwdonly = True)

   PCA Calculation.

   :param idat: List of PyGMI Data.
   :param ncmps: Number of components to use for filtering. The default is None. (meaning all).
   :param showlog: Function for printing text. The default is print.
   :param piter: Iteration function, used for progress bars. The default is iter.
   :param fwdonly: Option to perform forward calculation only. The default is True.

   :returns: * **odata** (:py:class:`list` of :py:class:`Data`) -- Output list of PyGMI Data. Can be forward or inverse transformed data.
             * **ev** (:py:class:`ndarray`) -- Explained variance, from PCA.


.. py:function:: pca_calc_fitlist(flist, ncmps = None, showlog = print, piter = iter, fwdonly = True)

   PCA Calculation with using list of files in common fit.

   :param flist: List of PyGMI Data. Can be 2D for multiple files.
   :param ncmps: Number of components to use for filtering. The default is None
                 (meaning all).
   :param showlog: Function for printing text. The default is print.
   :param piter: Iteration function, used for progress bars. The default is iter.
   :param fwdonly: Option to perform forward calculation only. The default is True.

   :returns: * **odata** (:py:class:`list` of :py:class:`Data`) -- Output list of PyGMI Data.Can be forward or inverse transformed data.
             * **ev** (:py:class:`ndarray`) -- Explained variance, from PCA.


.. py:function:: blockwise_cov(A)

   Blockwise covariance.

   :param A: Matrix.

   :returns: Covariance matrix.
   :rtype: :py:class:`ndarray`


.. py:function:: blockwise_dot(A, B, max_elements = 2**27)

   Compute the dot product of two matrices in a block-wise fashion.

   Only blocks of `A` with a maximum size of `max_elements` will be
   processed simultaneously.

   from : https://stackoverflow.com/questions/20983882/efficient-dot-products-of-large-memory-mapped-arrays

   :param A: MxN matrix.
   :param B: NxO matrix.
   :param max_elements: Maximum number of elements in a block. The default is int(2**27).

   :returns: Output dot product.
   :rtype: :py:class:`ndarray`


.. py:function:: standardise_signs(u, vh)

   Standardize the signs of U and Vh matrices from SVD.

   Ensures the largest absolute value in each column of U is positive.

   :param u: U matrix from SVD.
   :param vh: Vh matrix from SVD.

   :returns: * **u_std** (:py:class:`ndarray`) -- Standardized U matrix.
             * **vh_std** (:py:class:`ndarray`) -- Standardized Vh matrix.


