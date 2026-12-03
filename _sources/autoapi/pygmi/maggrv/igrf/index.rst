pygmi.maggrv.igrf
=================

.. py:module:: pygmi.maggrv.igrf

.. autoapi-nested-parse::

   IGRF calculations.

   This code is based on the GEOMAG software, with information given below. It was
   translated into Python from the GEOMAG code.

   | This program, originally written in FORTRAN, was developed using subroutines
   | written by   : A. Zunde
   |                USGS, MS 964, Box 25046 Federal Center, Denver, Co.  80225
   |                and
   |                S.R.C. Malin & D.R. Barraclough
   |                Institute of Geological Sciences, United Kingdom.

   | Translated
   | into C by    : Craig H. Shaffer
   |                29 July, 1988

   | Rewritten by : David Owens
   |                For Susan McLean

   | Maintained by: Stefan Maus
   | Contact      : stefan.maus@noaa.gov
   |                National Geophysical Data Center
   |                World Data Center-A for Solid Earth Geophysics
   |                NOAA, E/GC1, 325 Broadway,
   |                Boulder, CO  80303



Classes
-------

.. autoapisummary::

   pygmi.maggrv.igrf.IGRF


Functions
---------

.. autoapisummary::

   pygmi.maggrv.igrf.calc_igrf
   pygmi.maggrv.igrf.getshc
   pygmi.maggrv.igrf.extrapsh
   pygmi.maggrv.igrf.interpsh
   pygmi.maggrv.igrf.shval3
   pygmi.maggrv.igrf.dihf


Module Contents
---------------

.. py:class:: IGRF(parent=None)

   Bases: :py:obj:`pygmi.misc.BasicModule`


   IGRF field calculation.

   This produces two datasets. The first is an IGRF dataset for the area of
   interest, defined by some input magnetic dataset. The second is the IGRF
   corrected form of that input magnetic dataset.

   To do this, the input dataset must be reprojected from its local projection
   to degrees, where the IGRF correction will take place. This is done within
   this class.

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



.. py:function:: calc_igrf(data, sdate, *, sen_alt = 100, wkt = None, igrfonly = True, piter = iter, showlog = print)

   Calculate IGRF.

   :param data: Input DTM data.
   :param sdate: Survey date as decimal year.
   :param sen_alt: Sensor clearance. The default is 100.
   :param wkt: WKT projection. The default is None.
   :param igrfonly: Output IGRF only. The default is True.
   :param piter: Progress bar iterator. The default is iter.
   :param showlog: Display information. The default is print.

   :returns: * **outdata** (:py:class:`list`) -- List of output PyGMI Data.
             * **fmean** (:py:class:`float`) -- Total intensity mean.
             * **imean** (:py:class:`float`) -- Inclination mean.
             * **dmean** (:py:class:`float`) -- Declination mean.


.. py:function:: getshc(file, iflag, strec, nmax_of_gh, igh, gh)

   Read spherical harmonic coefficients from the specified model.

   Reads spherical harmonic coefficients from the specified model into an
   array (Schmidt quasi-normal internal spherical harmonic coefficients).

   | FORTRAN: Bill Flanagan, NOAA CORPS, DESDIS, NGDC, 325 Broadway,
   | Boulder CO.  80301
   | C: C. H. Shaffer, Lockheed Missiles and Space Company, Sunnyvale CA

   :param file: List of records from a file object
   :param iflag: Flag for SV equal to 1 or not equal to 1 for designated read
                 statements
   :param strec: Starting record number to read from model
   :param nmax_of_gh: Maximum degree and order of model
   :param igh: Index for Schmidt quasi-normal internal spherical harmonic coefficients.
   :param gh: Schmidt quasi-normal internal spherical harmonic coefficients.

   :returns: Schmidt quasi-normal internal spherical harmonic coefficients.
   :rtype: :py:class:`ndarray`


.. py:function:: extrapsh(date, dte1, nmax1, nmax2, igh, gh)

   Extrapolate a spherical harmonic model.

   Extrapolates linearly a spherical harmonic model with a rate-of-change
   model. Updates Schmidt quasi-normal internal spherical
   harmonic coefficients.

   | FORTRAN : A. Zunde, USGS, MS 964, box 25046 Federal Center, Denver,
   | CO. 80225
   | C : C. H. Shaffer, Lockheed Missiles and Space Company, Sunnyvale CA

   :param date: date of resulting model (in decimal year)
   :param dte1: date of base model
   :param nmax1: maximum degree and order of base model
   :param nmax2: maximum degree and order of rate-of-change model
   :param igh: Index for Schmidt quasi-normal internal spherical harmonic coefficients.
   :param gh: Schmidt quasi-normal internal spherical harmonic coefficients of
              base model and rate-of-change model

   :returns: * **nmax** (:py:class:`int`) -- maximum degree and order of resulting model
             * **gh** (:py:class:`ndarray`) -- Schmidt quasi-normal internal spherical harmonic coefficients of
               base model and rate-of-change model


.. py:function:: interpsh(date, dte1, nmax1, dte2, nmax2, igh, gh)

   Temporal Interpolation between two spherical harmonic models.

   Interpolates linearly, in time, between two spherical harmonic
   models.

   Updates Schmidt quasi-normal internal spherical harmonic
   coefficients.

   | FORTRAN : A. Zunde, USGS, MS 964, box 25046 Federal Center, Denver,
   | CO. 80225
   | C : C. H. Shaffer, Lockheed Missiles and Space Company, Sunnyvale CA

   :param date: Date of resulting model (in decimal year)
   :param dte1: date of earlier model
   :param nmax1: maximum degree and order of earlier model
   :param dte2: date of later model
   :param nmax2: maximum degree and order of later model
   :param igh: Index for Schmidt quasi-normal internal spherical harmonic coefficients.
   :param gh: Schmidt quasi-normal internal spherical harmonic coefficients of
              earlier model and internal model

   :returns: * **nmax** (:py:class:`int`) -- maximum degree and order of resulting model
             * **gh** (:py:class:`ndarray`) -- Schmidt quasi-normal internal spherical harmonic coefficients of
               earlier model and internal model


.. py:function:: shval3(igdgc, flat, flon, elev, nmax, igh, gh)

   Calculate field components from spherical harmonic (sh) models.

   This routine updates self.x, self.y, self.z (Northward, Eastward and
   vertically downward components respectively NED)

   Based on subroutine 'igrf' by D. R. Barraclough and S. R. C. Malin,
   report no. 71/1, institute of geological sciences, U.K.

   | FORTRAN : Norman W. Peddie, USGS, MS 964, box 25046 Federal Center,
   | Denver, CO. 80225
   | C : C. H. Shaffer, Lockheed Missiles and Space Company, Sunnyvale CA

   :param igdgc: indicates coordinate system used set equal to 1 if geodetic, 2 if
                 geocentric
   :param flat: north latitude, in degrees
   :param flon: east longitude, in degrees
   :param elev: WGS84 altitude above ellipsoid (igdgc=1), or radial distance from
                earth's center (igdgc=2)
   :param nmax: maximum degree and order of coefficients
   :param igh: Index for Schmidt quasi-normal internal spherical harmonic coefficients.
   :param gh: Schmidt quasi-normal internal spherical harmonic coefficients of
              earlier model and internal model

   :returns: * **x** (:py:class:`float`) -- Northward component (NED)
             * **y** (:py:class:`float`) -- Eastward component (NED)
             * **z** (:py:class:`float`) -- Vertically downward component (NED)


.. py:function:: dihf(x, y, z)

   Compute the geomagnetic d, i, h, and f from x, y, and z.

   This updates self.d, self.i, self.h and self.f (declination,
   inclination, horizontal intensity and total intensity).

   | FORTRAN : A. Zunde, USGS, MS 964, box 25046 Federal Center, Denver,
   | CO. 80225
   | C : C. H. Shaffer, Lockheed Missiles and Space Company, Sunnyvale CA

   :param x: northward component
   :param y: eastward component
   :param z: vertically-downward component

   :returns: * **h** (:py:class:`float`) -- Horizontal Intensity
             * **f** (:py:class:`float`) -- Total Intensity
             * **i** (:py:class:`float`) -- Inclination
             * **d** (:py:class:`float`) -- Declination


