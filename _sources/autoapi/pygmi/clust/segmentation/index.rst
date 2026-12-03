pygmi.clust.segmentation
========================

.. py:module:: pygmi.clust.segmentation

.. autoapi-nested-parse::

   Image segmentation routines, following Baatz and Schäpe (2000).



Classes
-------

.. autoapisummary::

   pygmi.clust.segmentation.ImageSeg


Functions
---------

.. autoapisummary::

   pygmi.clust.segmentation.segment1
   pygmi.clust.segmentation.get_l


Module Contents
---------------

.. py:class:: ImageSeg(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Image Segmentation GUI.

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



.. py:function:: segment1(data, *, scale = 500, wcolor = 0.5, wcompact = 0.5, doshape = True, showlog = print, piter = iter)

   Perform image segmentation.

   :param data: Input data.
   :param scale: Scale. The default is 500.
   :param wcolor: Colour weight. The default is 0.5.
   :param wcompact: Compactness weight. The default is 0.5.
   :param doshape: Perform shape segmentation. The default is True.
   :param showlog: Display information. The default is print.
   :param piter: Progress bar iterator. The default is iter.

   :returns: **omap** -- Output data.
   :rtype: :py:class:`numpy array`


.. py:function:: get_l(data)

   Get bounding box length.

   :param data: Input data.

   :returns: Bounding box length.
   :rtype: :py:class:`float`


