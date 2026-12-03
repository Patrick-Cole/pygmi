pygmi.rsense.change_viewer
==========================

.. py:module:: pygmi.rsense.change_viewer

.. autoapi-nested-parse::

   Change detection viewer.



Classes
-------

.. autoapisummary::

   pygmi.rsense.change_viewer.SceneViewer


Module Contents
---------------

.. py:class:: SceneViewer(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Scene viewer GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: capture()

      Capture all scenes in the current view as an animation.



   .. py:method:: ccapture()

      Capture.



   .. py:method:: compute_initial_figure(dat, dates)

      Compute initial figure.

      :param dat: PyGMI dataset.
      :param dates: Dates to show on title.



   .. py:method:: manip_change()

      Change manipulation or bands.



   .. py:method:: nextscene()

      Get next scene.



   .. py:method:: prevscene()

      Get previous scene.



   .. py:method:: newdata(indx)

      Get new dataset.

      :param indx: Current index.



   .. py:method:: update_plot(dat, dates)

      Update plot.

      :param dat: PyGMI dataset.
      :type dat: :py:class:`pygmi.raster.datatypes.Data`
      :param dates: Dates to show on title.
      :type dates: :py:class:`str`



   .. py:method:: updatescenelist()

      Update the scene list.

      :returns: Boolean to indicate success.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



