pygmi.misc
==========

.. py:module:: pygmi.misc

.. autoapi-nested-parse::

   Misc is a collection of routines which can be used in PyGMI in general.



Classes
-------

.. autoapisummary::

   pygmi.misc.EmittingStream
   pygmi.misc.BasicModule
   pygmi.misc.ContextModule
   pygmi.misc.PButtonBox
   pygmi.misc.QVStack2Layout
   pygmi.misc.PTime
   pygmi.misc.ProgressBar
   pygmi.misc.ProgressBarText


Functions
---------

.. autoapisummary::

   pygmi.misc.check_for_updates
   pygmi.misc.getinfo
   pygmi.misc.textwrap2


Module Contents
---------------

.. py:class:: EmittingStream(textWritten)

   Bases: :py:obj:`PySide6.QtCore.QObject`


   Class to intercept stdout for later use in a textbox.

   :param textwritten: Function to write text to.


   .. py:method:: write(text)

      Write text.

      :param text: Text to write.



   .. py:method:: flush()

      Flush.



   .. py:method:: fileno()

      File number.

      :returns: Returns -1.
      :rtype: :py:class:`int`



.. py:class:: BasicModule(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Basic Module.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: parent

      Reference to the parent routine

   .. attribute:: indata

      Dictionary of input datasets

   .. attribute:: outdata

      Dictionary of output datasets

   .. attribute:: ifile

      Input file, used in IO routines and to pass filename back to main.py

   .. attribute:: piter

      Reference to a progress bar iterator.

   .. attribute:: pbar

      Reference to a progress bar.

   .. attribute:: showlog

      Reference to a way to view messages, normally stdout or a Qt text box.

   .. attribute:: is_import

      Used to indicate whether a routine contains an import within.

   .. attribute:: projdata

      Project data.


   .. py:method:: settings(nodialog = False)

      Entry point into item.

      :param nodialog: Run settings without a dialog. The default is False.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: check_validation()

      Check a widget's validation.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: cmb_update(obj, txtlist)

      Update combo box.

      :param obj: Combo box to add data to.
      :param txtlist: List of strings to add to combo box.



   .. py:method:: data_init()

      Initialise Data.

      Entry point into routine. This entry point exists for the case where data must
      be initialised before entering at the standard 'settings' sub module.



   .. py:method:: loadproj(projdata)

      Load project data into class.

      :param projdata: Project data loaded from JSON project file.

      :returns: A check to see if settings was successfully run.
      :rtype: :py:class:`bool`



   .. py:method:: saveproj()

      Save project data from class.



   .. py:method:: saveobj(obj)

      Save an object to a dictionary.

      This is a convenience function for saving project information.

      :param obj: A variable to be saved.



.. py:class:: ContextModule(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QDialog`


   Context Module.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: parent

      Reference to the parent routine

   .. attribute:: indata

      Dictionary of input datasets

   .. attribute:: outdata

      Dictionary of output datasets

   .. attribute:: piter

      Reference to a progress bar iterator.

   .. attribute:: pbar

      Reference to a progress bar.

   .. attribute:: showlog

      Reference to a way to view messages, normally stdout or a Qt text box.


   .. py:method:: check_validation()

      Check a widget's validation.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: cmb_update(obj, txtlist, curindex = 0)

      Update combo box.

      :param obj: Combo box to add data to.
      :param txtlist: List of strings to add to combo box.
      :param curindex: Current index.



   .. py:method:: run()

      Run context menu item.



.. py:class:: PButtonBox(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QWidget`


   Custom buttonbox with help.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: help_docs()

      Help Routine.



.. py:class:: QVStack2Layout(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QGridLayout`


   QVStack2Layout custom Qt QGridLayot.

   This works like VBoxLayout, except each row takes two widgets.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: addWidget(widget1, widget2)

      Add two widgets on a row, widget can also be text.

      :param widget1: First Widget or Label on the row.
      :param widget2: Last Widget.



   .. py:method:: addWidgetOld(*args, **kwargs)

      Original Add Widget.



.. py:class:: PTime

   PTime class.

   Main class in the ptimer module. Once activated, this class keeps track
   of all time since activation. Times are stored whenever its methods are
   called.

   .. attribute:: tchk

      List of times generated by the time.perf_counter routine.


   .. py:method:: since_first_call(msg = 'since first call', show = True)

      Time lapsed since first call.

      This function prints out a message and lets you know the time
      passed since the first call.

      :param msg: Optional message, by default "since first call"
      :param show: Show output, by default True.

      :returns: Time difference.
      :rtype: :py:class:`float`



   .. py:method:: since_last_call(msg = 'since last call', show = True)

      Time lapsed since last call.

      This function prints out a message and lets you know the time
      passed since the last call.

      :param msg: Optional message
      :param show: Show output, by default True.

      :returns: Time difference.
      :rtype: :py:class:`float`



.. py:class:: ProgressBar(parent=None)

   Bases: :py:obj:`PySide6.QtWidgets.QProgressBar`


   Qt custom progress bar.

   Progress Bar routine which expands the QProgressBar class slightly so that there is a time function
   as well as a convenient of calling it via an iterable.

   :param parent: Reference to the parent routine. The default is None.

   .. attribute:: otime

      This is the original time recorded when the progress bar starts.

   .. attribute:: total

      Maximum progress bar value. The default is 100.


   .. py:method:: iter(iterable)

      Iterate Routine.

      :param iterable: Iterable for progress bar to track.

      :Yields: :py:class:`object` -- Object in iterable.



   .. py:method:: to_max()

      Set the progress to maximum.



.. py:class:: ProgressBarText

   Text Progress bar.

   .. attribute:: otime

      This is the original time recorded when the progress bar starts.

   .. attribute:: total

      Maximum progress bar value. The default is 100.


   .. py:method:: iter(iterable)

      Iterate Routine.

      :param iterable: Iterable for progress bar to track.

      :Yields: :py:class:`object` -- Object in iterable.



   .. py:method:: printprogressbar(iteration, suffix = '')

      Call in a loop to create terminal progress bar.

      Code by Alexander Veysov. (https://gist.github.com/snakers4).

      :param iteration: Current iteration
      :param suffix: Suffix string. The default is ''.



   .. py:method:: setMaximum(val)

      Set the maximum value.

      :param val: Maximum value of progressbar.



   .. py:method:: setValue(val)

      Set the progressbar value.

      :param val: Value of progressbar.



   .. py:method:: to_max()

      Set the progress to maximum.



.. py:function:: check_for_updates()

   Check GitHub for updates.

   :returns: Version path, embedded in an html string.
   :rtype: :py:class:`str`


.. py:function:: getinfo(txt = None, reset = False, hide = False)

   Get time and memory info.

   :param txt: Descriptor used for headings, by default None
   :param reset: Flag used to reset the time difference to zero, by default False
   :param hide: Hide the output text. Useful if you don't want to show the initialising reading, by default False


.. py:function:: textwrap2(text, width, placeholder = '...', max_lines = None)

   Provide slightly different placeholder functionality to textwrap.

   Placeholders will be a part of last line, instead of replacing it.

   :param text: Text to wrap.
   :param width: Maximum line length.
   :param placeholder: Placeholder when lines exceed max_lines. The default is '...'.
   :param max_lines: Maximum number of lines. The default is None.

   :returns: Output wrapped text.
   :rtype: :py:class:`str`


