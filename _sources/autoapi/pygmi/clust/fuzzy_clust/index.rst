pygmi.clust.fuzzy_clust
=======================

.. py:module:: pygmi.clust.fuzzy_clust

.. autoapi-nested-parse::

   Fuzzy clustering is a set of clustering routines.

   This makes use of fuzzy logic.



Classes
-------

.. autoapisummary::

   pygmi.clust.fuzzy_clust.FuzzyClust


Functions
---------

.. autoapisummary::

   pygmi.clust.fuzzy_clust.fuzzyclust
   pygmi.clust.fuzzy_clust.fuzzy_means
   pygmi.clust.fuzzy_clust.fuzzy_dist
   pygmi.clust.fuzzy_clust.xie_beni


Module Contents
---------------

.. py:class:: FuzzyClust(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Fuzzy clustering GUI class.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: combo()

      Set up combo box to choose algorithm.



   .. py:method:: initchange()

      Set up radio button to choose initialisation type.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: update_vars()

      Update the variables.



.. py:function:: fuzzyclust(data, cltype = 'fuzzy c-means', min_cluster = 5, max_cluster = 5, cov_constr = 0.0, no_runs = 1, max_iter = 100, expo = 1.5, term_thresh = 1e-05, init_type = 'random', showlog = print, piter = iter)

   Fuzzy Clustering.

   :param data: List of PyGMI data.
   :param cltype: Clustering method, by default 'k-means'
   :param min_cluster: Minimum number of clusters, by default 5
   :param max_cluster: Maximum number of clusters, by default 5
   :param cov_constr: Scalar between [0 1], by default 0.
   :param no_runs: Number of runs, by default 1
   :param max_iter: Maximum iterations, by default 100
   :param expo: Fuzzification exponent, by default 1.5
   :param term_thresh: Terminating threshold, by default 0.00001
   :param init_type: Initial guess, by default 'random'
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: List of raster datasets of classes.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: fuzzy_means(data, no_clust, init, centfix, maxit, term_thresh, expo, cltype, cov_constr, showlog = print, piter = iter)

   Fuzzy clustering.

   Finds NO_CLUST clusters in the data set DATA.. Supported algorithms are fuzzy c-means,
   Gustafson-Kessel, advanced fuzzy c-means.

   :param data: DATA is size M-by-N, where M is the number of samples and N is the number of coordinates
                (attributes) for each sample.
   :param no_clust: Number of clusters.
   :param init: INIT may be set to [], in this case the FCM generates random initial center locations to start
                the algorithm. Alternatively, INIT can be of matrix type, either containing a user-given
                membership matrix [NO_CLUST M] or a cluster center matrix [NO_CLUST, N].
   :param centfix: Constrains the position of cluster centers.
   :param maxit: MAXIT give the maximum number of iterations.
   :param term_thresh: Gives the required minimum improvement in per cent per
                       iteration. (termination threshold)
   :param expo: Fuzzification exponent.
   :param cltype: either 'FCM' for fuzzy c-means (spherically shaped clusters),
                  'DET' for advanced fuzzy c-means (ellipsoidal clusters, all  clusters use the same ellipsoid),
                  or 'GK' for Gustafson-Kessel clustering (ellipsoidal clusters, each cluster uses its own
                  ellipsoid).
   :param cov_constr: COV_CONSTR applies only to the GK algorithm. constrains the cluster shape towards spherical
                      clusters to avoid needle-like clusters.
                      COV_CONSTR = 1 make the GK algorithm equal to the FCM algorithm,
                      COV_CONSTR = 0 results in no constraining of the covariance matrices of the clusters.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: * :py:class:`uuu` -- This membership function matrix contains the grade of membership of each data sample to each
               cluster.
             * :py:class:`cent` -- The coordinates for each cluster center are returned in the rows of the matrix CENT.
             * :py:class:`obj_fcn` -- At each iteration, an objective function is minimized to find the best location for the
               clusters and its values are returned in OBJ_FCN.
             * :py:class:`xbi` -- Xie beni index.


.. py:function:: fuzzy_dist(cent, data, uuu, expo, cltype, cov_constr)

   Fuzzy distance calculation.

   :param cent: Class centers.
   :param data: Input data.
   :param uuu: Membership function matrix.
   :param expo: Fuzzification exponent.
   :param cltype: Clustering type.
   :param cov_constr: Applies only to the GK algorithm. constrains the cluster shape towards spherical clusters.

   :returns: Output data.
   :rtype: :py:class:`ndarray`


.. py:function:: xie_beni(data, expo, uuu, center, edist)

   Calculate the Xie-Beni index.

   Accepts missing values when given as nan elements in the data base). A
   small Xie-Beni index is optimal.

   :param data: Input dataset
   :param expo: Fuzzification exponent.
   :param uuu: Membership matrix (FCM) or cluster index values (k-means)
   :param center: Cluster centers
   :param edist: Euclidean distances/

   :returns: Xie beni index
   :rtype: :py:class:`ndarray`


