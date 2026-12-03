pygmi.clust.crisp_clust
=======================

.. py:module:: pygmi.clust.crisp_clust

.. autoapi-nested-parse::

   Crisp clustering is a set of clustering routines.

   This uses standard statistical methods, as opposed to fuzzy methods.



Classes
-------

.. autoapisummary::

   pygmi.clust.crisp_clust.CrispClust


Functions
---------

.. autoapisummary::

   pygmi.clust.crisp_clust.crispclust
   pygmi.clust.crisp_clust.crisp_means
   pygmi.clust.crisp_clust.gcentroids
   pygmi.clust.crisp_clust.gdist


Module Contents
---------------

.. py:class:: CrispClust(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Crisp cluster GUI class.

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



.. py:function:: crispclust(data, cltype = 'k-means', min_cluster = 5, max_cluster = 5, cov_constr = 0.0, no_runs = 1, max_iter = 100, term_thresh = 1e-05, init_type = 'random', showlog = print, piter = iter)

   Crisp Clustering.

   :param data: List of PyGMI data.
   :param cltype: Clustering method, by default 'k-means'
   :param min_cluster: minimum number of clusters, by default 5
   :param max_cluster: maximum number of clusters, by default 5
   :param cov_constr: scalar between [0 1], by default 0.
   :param no_runs: number of runs, used in random guess, by default 1
   :param max_iter: maximum iterations, by default 100
   :param term_thresh: terminating threshold, by default 0.00001
   :param init_type: initial guess, by default 'random'
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: List of raster datasets of classes.
   :rtype: :py:class:`list` of :py:class:`Data`


.. py:function:: crisp_means(data, no_clust, cent, centfix, maxit, term_thresh, cltype, cov_constr, showlog = print, piter = iter)

   Script enables the crisp clustering of COMPLETE multi-variate datasets.

   :param data: N x P matrix containing the data to be clustered, N is number of samples, P is number of
                different attributes available for each sample.
   :param no_clust: Number of clusters to be used.
   :param cent: Cluster centre positions, either empty [] --> randomly guessed center positions will be used
                for initialisation or NO_CLUSTxP matrix
   :param centfix: Constrains the position of cluster centers, if CENTFIX is empty, cluster centers can freely
                   vary during cluster analysis, otherwise CENTFIX is of equal size to CENT and gives an absolute
                   deviation from initial center positions that should not be exceeded during clustering. Note,
                   CETNFIX applies only if center values are provided by the user.
   :param maxit: Number of maximal allowed iterations.
   :param term_thresh: Termination threshold, either empty [] --> go for the maximum number of iterations MAXIT or a
                       scalar giving the minimum reduction of the size of the objective function for two consecutive
                       iterations in Percent.
   :param cltype: Either 'kmeans' --> kmeans cluster analysis (spherically shaped cluster), 'det' --> uses the
                  determinant criterion of Spath, H., "Cluster-Formation and Analyse, chapter3" (ellipsoidal
                  clusters, all cluster use the same ellipsoid), or 'vardet' --> Spath, H., chapter 4 (each
                  cluster uses its individual ellipsoid). Note: the latter is the crisp version of the
                  Gustafson-Kessel algorithm.
   :param cov_constr: Scalar between [0 1], values > 0 trim the covariance matrix to avoid needle-like ellipsoids for
                      the clusters, applies only for cltype='vardet', but must always be provided.
   :param showlog: Show information using a function. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: * **idx** (:py:class:`ndarray`) -- cluster index number for each sample after the last iteration, column vector.
             * **cent** (:py:class:`ndarray`) -- matrix with cluster centre positions after last iteration, one cluster centre per row.
             * **obj_fcn** (:py:class:`ndarray`) -- Vector, size of the objective function after each iteration.


.. py:function:: gcentroids(data, index, no_clust, mindist)

   G Centroids.

   :param data: Input data.
   :param index: Cluster index number for each sample.
   :param no_clust: Number of clusters to be used.
   :param mindist: Minimum distances.

   :returns: * **centroids** (:py:class:`ndarray`) -- Centroids
             * **index** (:py:class:`ndarray`) -- Index


.. py:function:: gdist(data, center, index, no_clust, cltype, cov_constr)

   G Dist routine.

   :param data: Input data.
   :param center: center of each class.
   :param index: Cluster index number for each sample.
   :param no_clust: Number of clusters to be used.
   :param cltype: Clustering type.
   :param cov_constr: scalar between [0 1].

   :returns: Output data.
   :rtype: :py:class:`ndarray`


