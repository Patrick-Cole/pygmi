pygmi.rsense.usgs
=================

.. py:module:: pygmi.rsense.usgs

.. autoapi-nested-parse::

   USGS SPECPR import.



Functions
---------

.. autoapisummary::

   pygmi.rsense.usgs.SPECPR
   pygmi.rsense.usgs.case1
   pygmi.rsense.usgs.unpack_icflag


Module Contents
---------------

.. py:function:: SPECPR(ifile)

   SPECPR import function.

   :param ifile: Input file.

   :returns: Output spectra.
   :rtype: :py:class:`dict`


.. py:function:: case1(dat)

   Case 1.

   :param dat: Binary record.

   :returns: Output record.
   :rtype: :py:class:`dict`


.. py:function:: unpack_icflag(icflag)

   Unpack the bits from icflag.

   :param icflag: Binary icflag.

   :returns: Unpacked bits.
   :rtype: :py:class:`list`


