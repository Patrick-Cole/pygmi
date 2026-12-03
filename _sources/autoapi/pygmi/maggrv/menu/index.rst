pygmi.maggrv.menu
=================

.. py:module:: pygmi.maggrv.menu

.. autoapi-nested-parse::

   Magnetic menu routines.



Classes
-------

.. autoapisummary::

   pygmi.maggrv.menu.MenuWidget


Module Contents
---------------

.. py:class:: MenuWidget(parent=None)

   Widget class to call the main interface.

   This widget class creates the raster menus to be found on the main
   interface. Normal as well as context menus are defined here.

   :param parent: Reference to MainWidget class found in main.py. Default is None.


   .. py:method:: cont()

      Compute Continuation.



   .. py:method:: depth_susc()

      Depth and Susceptibility calculations.



   .. py:method:: rtp()

      Compute RTP.



   .. py:method:: tilt()

      Compute tilt angle.



   .. py:method:: asig()

      Compute analytic signal.



   .. py:method:: igrf()

      Compute IGRF.



   .. py:method:: mfilt()

      Compute Matched Filtering.



   .. py:method:: import_data()

      Import data.



   .. py:method:: process_data()

      Process data.



