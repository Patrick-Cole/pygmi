pygmi.pfmod.grvmag3d
====================

.. py:module:: pygmi.pfmod.grvmag3d

.. autoapi-nested-parse::

   Gravity and magnetic field calculations.

   This uses the following algorithms:

   .. rubric:: References

   Singh, B., Guptasarma, D., 2001. New method for fast computation of gravity
   and magnetic anomalies from arbitrary polyhedral. Geophysics 66, 521-526.

   Blakely, R.J., 1996. Potential Theory in Gravity and Magnetic Applications,
   1st edn. Cambridge University Press, Cambridge, UK, 441 pp. 200-201



Classes
-------

.. autoapisummary::

   pygmi.pfmod.grvmag3d.PlotTest
   pygmi.pfmod.grvmag3d.GravMag
   pygmi.pfmod.grvmag3d.GeoData


Functions
---------

.. autoapisummary::

   pygmi.pfmod.grvmag3d.calc_demag
   pygmi.pfmod.grvmag3d.save_layer
   pygmi.pfmod.grvmag3d.gridmatch
   pygmi.pfmod.grvmag3d.calc_field
   pygmi.pfmod.grvmag3d.sum_fields
   pygmi.pfmod.grvmag3d.quick_model
   pygmi.pfmod.grvmag3d.dircos
   pygmi.pfmod.grvmag3d.dat_extent


Module Contents
---------------

.. py:class:: PlotTest(data=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Plot Raster Class.


   .. py:method:: update_raster(lmod2)

      Update the raster plot.

      :param lmod2: Lithology dataset to be used.



.. py:class:: GravMag(parent=None)

   The GravMag class holds generic magnetic and gravity modelling routines.

   Routine that will calculate the final versions of the field. Other,
   related code is here as well, such as the inversion routines.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: calc_field_mag()

      Pre field-calculation routine.



   .. py:method:: calc_field_grav()

      Pre field-calculation routine.



   .. py:method:: calc_field_mag_changes()

      Calculate only magnetic field changes.



   .. py:method:: calc_field_grav_changes()

      Calculate only gravity field changes.



   .. py:method:: calc_field2(showreports = False, magcalc = False)

      Calculate magnetic and gravity field.

      :param showreports: Flag for showing reports. The default is False.
      :param magcalc: Flag for choosing the magnetic calculation. The default is False.



   .. py:method:: calc_regional()

      Calculate magnetic and gravity regional.

      Calculates a gravity and magnetic regional value based on a single
      solid lithology model. The principle is that the maximum value for a
      solid model with fixed extents and depth, using the most COMMON
      lithology, would be the MAXIMUM AVERAGE value for any model which we
      would do. Therefore the regional is simply:

          REGIONAL = OBS GRAVITY MEAN - CALC GRAVITY MAX

      This routine calculates the last term.




   .. py:method:: test_pattern()

      Displays a test pattern of the data.

      This is an indication of the edge of model field decay. It gives an
      idea about how reliable the calculated field on the edge of the model
      is.




   .. py:method:: update_graph(grvval, magval, modind)

      Update the graph.

      :param grvval: Array of gravity values.
      :param magval: Array of magnetic values.
      :param modind: Model indices.



.. py:class:: GeoData(parent, ncols = 10, nrows = 10, numz = 10, dxy = 10.0, d_z = 10.0, mht = 80.0, ght = 0.0)

   Data layer class.

   This class defines each geological type and calculates the field
   for one cube from the standard definitions.

   The is a class which contains the geophysical information for a single
   lithology. This includes the final calculated field for that lithology
   only.

   :param parent: Reference to the parent routine.
   :param ncols: Number of columns in the model.
   :param nrows: Number of rows in the model.
   :param numz: Number of layer in the model.
   :param dxy: X and Y size of each voxel.
   :param d_z: Layer thickness.
   :param mht: Magnetic sensor height.
   :param ght: Gravity sensor height.


   .. py:method:: calc_origin_grav(hcor = None)

      Calculate the field values for the lithologies.

      :param hcor: Height corrections. The default is None.



   .. py:method:: calc_origin_mag(hcor = None, demag = False)

      Calculate the field values for the lithologies.

      :param hcor: Height corrections. The default is None.
      :param demag: Do demagnetization.



   .. py:method:: rho()

      Return the density contrast.

      :returns: Density contrast.
      :rtype: :py:class:`float`



   .. py:method:: set_xyz(ncols, nrows, numz, g_dxy, mht, ght, d_z, dxy = None, modified = True)

      Sets/updates xyz parameters.

      :param ncols: Number of columns.
      :type ncols: :py:class:`int`
      :param nrows: Number of rows.
      :type nrows: :py:class:`int`
      :param numz: Number of layers.
      :type numz: :py:class:`int`
      :param g_dxy: Grid spacing in x and y direction.
      :type g_dxy: :py:class:`float`
      :param mht: Magnetic sensor height.
      :type mht: :py:class:`float`
      :param ght: Gravity sensor height.
      :type ght: :py:class:`float`
      :param d_z: Model spacing in z direction.
      :type d_z: :py:class:`float`
      :param dxy: Model spacing in x and y direction. The default is None.
      :type dxy: :py:class:`float`, *optional*
      :param modified: Whether the model was modified. The default is True.
      :type modified: :py:class:`bool`, *optional*



   .. py:method:: set_xyz12()

      Set x12, y12, z12.

      This is the limits of the cubes for the model




   .. py:method:: gboxmain(xobs, yobs, zobs, hcor)

      Gbox routine by Blakely.

      Note: xobs, yobs and zobs must be floats or there will be problems
      later.

      Subroutine GBOX computes the vertical attraction of a
      rectangular prism.  Sides of prism are parallel to x,y,z axes,
      and z axis is vertical down.

      Input parameters:
      |    Observation point is (x0,y0,z0).  The prism extends from x1
      |    to x2, from y1 to y2, and from z1 to z2 in the x, y, and z
      |    directions, respectively.  Density of prism is rho.  All
      |    distance parameters in units of m;

      Output parameters:
      |    Vertical attraction of gravity, g, in mGal/rho.
      |    Must still be multiplied by rho outside routine.
      |    Done this way for speed.

      :param xobs: Observation X coordinates.
      :param yobs: Observation Y coordinates.
      :param zobs: Observation Z coordinates.
      :param hcor: Height corrections.



   .. py:method:: mboxmain(xobs, yobs, zobs, hcor, demag = False)

      Mbox routine by Blakely.

      Note: xobs, yobs and zobs must be floats or there will be problems
      later.

      Subroutine MBOX computes the total field anomaly of an infinitely
      extended rectangular prism.  Sides of prism are parallel to x,y,z
      axes, and z is vertical down.  Bottom of prism extends to infinity.
      Two calls to mbox can provide the anomaly of a prism with finite
      thickness; e.g.,

      |    call mbox(x0,y0,z0,x1,y1,z1,x2,y2,mi,md,fi,fd,m,theta,t1)
      |    call mbox(x0,y0,z0,x1,y1,z2,x2,y2,mi,md,fi,fd,m,theta,t2)
      |    t=t1-t2

      Requires subroutine DIRCOS.  Method from Bhattacharyya (1964).

      Input parameters:
      |    Observation point is (x0,y0,z0).  Prism extends from x1 to
      |    x2, y1 to y2, and z1 to infinity in x, y, and z directions,
      |    respectively.  Magnetization defined by inclination mi,
      |    declination md, intensity m.  Ambient field defined by
      |    inclination fi and declination fd.  X axis has declination
      |    theta. Distance units are irrelevant but must be consistent.
      |    Angles are in degrees, with inclinations positive below
      |    horizontal and declinations positive east of true north.
      |    Magnetization in A/m.

      Output parameters:
      |    Total field anomaly t, in nT.

      :param xobs: Observation X coordinates.
      :param yobs: Observation Y coordinates.
      :param zobs: Observation coordinate.
      :param hcor: Height corrections.
      :param demag: Do demagnetization.



.. py:function:: calc_demag(mvec, k, dxy, dz)

   Calculate demagnetisation correction.

   :param mvec: Body Magnetisation.
   :param k: susceptibility.
   :param dxy: cell width.
   :param dz: cell height.

   :returns: Corrected magnetisation.
   :rtype: :py:class:`ndarray`


.. py:function:: save_layer(mlist)

   Routine to save the mlayer and glayer to a file.

   :param mlist: Tuple with 2 elements - lithology name and LithModel.

   :returns: Link to a temporary file.
   :rtype: :py:class:`IO`


.. py:function:: gridmatch(lmod, ctxt, rtxt)

   Match the rows and columns of the second grid to the first grid.

   :param lmod: Lithology Model.
   :param ctxt: First grid text label.
   :param rtxt: Second grid text label.

   :returns: Numpy array of data.
   :rtype: :py:class:`ndarray`


.. py:function:: calc_field(lmod, pbars=None, showtext=None, parent=None, showreports = False, magcalc = False, demag = False)

   Calculate magnetic and gravity field.

   This function calculates the magnetic and gravity field. It has two
   different modes of operation, by using the magcalc switch. If magcalc=True
   then magnetic fields are calculated, otherwise only gravity is calculated.

   :param lmod: PyGMI lithological model
   :param pbars: progress bar routine if available. (internal use)
   :param showtext: showtext routine if available. (internal use)
   :param parent: parent routine, the default is None.
   :param showreports: show extra reports, the default is False.
   :param magcalc: if True, calculates magnetic data, otherwise only gravity.
   :param demag: calculate demagnetization. The default is False.

   :returns: dictionary of items of type Data.
   :rtype: :py:class:`dict` of :py:class:`Data`


.. py:function:: sum_fields(k, mgval, numx, numy, modind, aaa0, aaa1, mlayers, hcorflat, mijk)

   Sum magnetic and gravity field datasets to produce final model field.

   :param k: k index.
   :param mgval: Magnetic or gravity data being summed.
   :param numx: Number of x elements.
   :param numy: Number of y elements.
   :param modind: model with indices representing lithologies.
   :param aaa0: x indices for offsets.
   :param aaa1: y indices for offsets.
   :param mlayers: Layer fields for summation.
   :param hcorflat: Height correction.
   :param mijk: Current lithology index.

   :returns: Output summed data.
   :rtype: :py:class:`ndarray`


.. py:function:: quick_model(numx = 50, numy = 40, numz = 5, dxy = 100.0, d_z = 100.0, tlx = 0.0, tly = 0.0, tlz = 0.0, mht = 100.0, ght = 0.0, finc = -67, fdec = -17, inputliths = None, susc = None, dens = None, minc = None, mdec = None, mstrength = None, hintn = 30000.0)

   Quick model function.

   :param numx: Number of x elements. The default is 50.
   :param numy: Number of y elements. The default is 40.
   :param numz: number of z elements (layers). The default is 5.
   :param dxy: Cell size in x and y direction. The default is 100..
   :param d_z: Layer thickness. The default is 100..
   :param tlx: Top left x coordinate. The default is 0..
   :param tly: Top left y coordinate. The default is 0..
   :param tlz: Top left z coordinate. The default is 0..
   :param mht: Magnetic sensor height. The default is 100..
   :param ght: Gravity sensor height. The default is 0..
   :param finc: Magnetic field inclination (degrees). The default is -67.
   :param fdec: Magnetic field declination (degrees). The default is -17.
   :param inputliths: List of input lithologies. The default is None.
   :param susc: List of susceptibilities. The default is None.
   :param dens: List of densities. The default is None.
   :param minc: List of remanent inclinations (degrees). The default is None.
   :param mdec: List of remanent declinations (degrees). The default is None.
   :param mstrength: List of remanent magnetisations (A/m). The default is None.
   :param hintn: Magnetic field strength (nT). The default is 30000.

   :returns: Output model.
   :rtype: :py:class:`LithModel`


.. py:function:: dircos(incl, decl, azim)

   Compute direction cosines from inclination and declination.

   :param incl: inclination in degrees positive below horizontal.
   :param decl: declination in degrees positive east of true north.
   :param azim: azimuth of x axis in degrees positive east of north.

   :returns: * **aaa** (:py:class:`float`) -- First direction cosine.
             * **bbb** (:py:class:`float`) -- Second direction cosine.
             * **ccc** (:py:class:`float`) -- Third direction cosine.


.. py:function:: dat_extent(dat, axes)

   Get the extent of the dat variable.

   :param dat: PyGMI raster dataset.
   :param axes: Matplotlib axes.

   :returns: * :py:class:`left` -- Left coordinate.
             * :py:class:`right` -- Right coordinate.
             * :py:class:`bottom` -- Bottom coordinate.
             * :py:class:`top` -- Top coordinate.


