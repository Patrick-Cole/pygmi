pygmi.em.tdem
=============

.. py:module:: pygmi.em.tdem

.. autoapi-nested-parse::

   Time Domain EM inversion, based on the SimPEG library.



Classes
-------

.. autoapisummary::

   pygmi.em.tdem.MyMplCanvas
   pygmi.em.tdem.TDEM1D


Functions
---------

.. autoapisummary::

   pygmi.em.tdem.tonumber


Module Contents
---------------

.. py:class:: MyMplCanvas

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Matplotlib canvas widget for the actual plot.


   .. py:method:: update_line(sigma, z, times_off, zobs, zpred)

      Update the plot from data.

      :param sigma: Conductivity values.
      :param z: Depth values.
      :param times_off: Time.
      :param zobs: Observed dBz/dt.
      :param zpred: Predicted dBz/dt.



   .. py:method:: disp_wave(times, wave, title)

      Display waveform.

      :param times: Times.
      :param wave: Waveform amplitude.
      :param title: Title.



.. py:class:: TDEM1D(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   TDEM 1D inversion GUI.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: apply()

      Invert the data.



   .. py:method:: change_source()

      Change Source.



   .. py:method:: disp_wave()

      Display the waveform.



   .. py:method:: update_wave()

      Update the waveform.

      :returns: TDEM Waveform.
      :rtype: :py:class:`object`



   .. py:method:: get_wfile(filename = '')

      Get the window time filename.

      :param filename: filename (txt). The default is ''.



   .. py:method:: change_line()

      Combo to change line.



   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



.. py:function:: tonumber(test, alttext = None)

   Check if something is a number or matches alttext.

   :param test: Text to test.
   :param alttext: Alternate text to test. The default is None.

   :returns: Returns a lower case version of alttext, or a number.
   :rtype: :py:class:`str` or :py:class:`int` or :py:class:`float`


