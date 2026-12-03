pygmi.rsense.render_html
========================

.. py:module:: pygmi.rsense.render_html

.. autoapi-nested-parse::

   Render html, by bmika1.



Exceptions
----------

.. autoapisummary::

   pygmi.rsense.render_html.BrowserNotFoundException
   pygmi.rsense.render_html.UnknownBrowserException


Functions
---------

.. autoapisummary::

   pygmi.rsense.render_html.render_in_browser


Module Contents
---------------

.. py:exception:: BrowserNotFoundException(browser)

   Bases: :py:obj:`Exception`


   Browser not found Exception.


.. py:exception:: UnknownBrowserException(e)

   Bases: :py:obj:`Exception`


   Unknown browser exception.


.. py:function:: render_in_browser(html_string, save_path = None, browser = None)

   Render the HTML content in a web browser.

   :param html_string: The HTML content as a string.
   :param save_path: The path to save the HTML content as a file., by default None.
                     If provided, the HTML content will be saved to the specified file
                     and opened from it. If not provided or set to None, a temporary file
                     will be created in the operating system's default temporary directory.
                     The temporary file will be removed once the rendering is complete.
                     IMPORTANT: Please provide an absolute path to your file.
   :param browser: The web browser to use (i.e. "chrome", "safari"), by default None.
                   If provided, the HTML content will be opened using the specified browser.
                   If not provided or set to None, the default browser will be used.


