pygmi.maggrv.matchedfilt
========================

.. py:module:: pygmi.maggrv.matchedfilt

.. autoapi-nested-parse::

   Matched filtering routine.



Classes
-------

.. autoapisummary::

   pygmi.maggrv.matchedfilt.MatchedFilt


Functions
---------

.. autoapisummary::

   pygmi.maggrv.matchedfilt.getbutter


Module Contents
---------------

.. py:class:: MatchedFilt(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   Primary class for matched filtering.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: calculate()

      Calculate matched filter.



   .. py:method:: fftprep()

      FFT preparation when choosing band.



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: getbutter(lowcut, highcut, f, order = 5)

   Create Butterworth bandpass filter.

   :param lowcut: Low cutoff frequencies.
   :type lowcut: :py:class:`list` of :py:class:`floats`
   :param highcut: High cutoff frequencies.
   :type highcut: :py:class:`list` of :py:class:`floats`
   :param f: List of frequencies, ending in Nyquist frequency.
   :type f: :py:class:`numpy array`
   :param order: Order of the filter. The default is 5.
   :type order: :py:class:`int`

   :returns: **filt** -- List of 1D Butterworth filters.
   :rtype: :py:class:`list`


