pygmi.pfmod.mvis3d
==================

.. py:module:: pygmi.pfmod.mvis3d

.. autoapi-nested-parse::

   Code for the 3D potential field model visualisation.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.mvis3d.Mod3dDisplay
   pygmi.pfmod.mvis3d.MySunCanvas


Functions
---------

.. autoapisummary::

   pygmi.pfmod.mvis3d.updatemod
   pygmi.pfmod.mvis3d.calc_norms
   pygmi.pfmod.mvis3d.normalize_v3
   pygmi.pfmod.mvis3d.MarchingCubes
   pygmi.pfmod.mvis3d.InterpolateVertices
   pygmi.pfmod.mvis3d.fancyindex
   pygmi.pfmod.mvis3d.bitget
   pygmi.pfmod.mvis3d.bitset
   pygmi.pfmod.mvis3d.sub2ind
   pygmi.pfmod.mvis3d.ind2sub
   pygmi.pfmod.mvis3d.GetTables


Module Contents
---------------

.. py:class:: Mod3dDisplay(parent=None)

   Bases: :py:obj:`pygmi.misc.ContextModule`


   Widget class to call the main interface.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: setupui()

      Set up UI.



   .. py:method:: closeEvent(QCloseEvent)

      Close event.

      :param QCloseEvent: Close event.



   .. py:method:: change_light()

      Change light type.



   .. py:method:: save()

      Save a JPG or PNG.



   .. py:method:: update_for_kmz()

      Update for the kmz file.



   .. py:method:: change_defs()

      List widget routine.



   .. py:method:: data_init()

      Initialise data.



   .. py:method:: set_selected_liths()

      Set the selected lithologies.



   .. py:method:: mod3d_vs()

      Vertical slider used to scale 3D view.



   .. py:method:: resetlight()

      Reset light to the current model position.



   .. py:method:: sunclick(event)

      Sunclick event is used to track changes to the sunshading.

      :param event: event returned by matplotlib when a button is pressed



   .. py:method:: update_color()

      Update colour only.



   .. py:method:: run()

      Entry point into the routine, used to run context menu item.

      :returns: True if successful, False otherwise.
      :rtype: :py:class:`bool`



   .. py:method:: update_plot()

      Update 3D model.



   .. py:method:: update_model(issmooth = None)

      Update the 3D model.

      Faces, nodes and face normals are calculated here, from the voxel
      model.

      :param issmooth: Flag to indicate a smooth model. The default is None.



   .. py:method:: update_model2()

      Update the 3D model part 2.



.. py:class:: MySunCanvas(parent=None)

   Bases: :py:obj:`matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`


   Canvas for the sunshading tool.

   :param parent: Reference to the parent routine. The default is None.


   .. py:method:: init_graph()

      Initialise graph.



.. py:function:: updatemod(gdat2, cindx, cloc)

   Update model without smoothing.

   :param gdat2: Model values.
   :param cindx: Corner index.
   :param cloc: Corner location.

   :returns: * **newcorners** (:py:class:`ndarray`) -- New corner coordinates.
             * **newfaces** (:py:class:`ndarray`) -- New face indices.


.. py:function:: calc_norms(faces, vtx)

   Calculate normals.

   :param faces: Array of faces.
   :param vtx: Array of vertices.

   :returns: output normals.
   :rtype: :py:class:`ndarray`


.. py:function:: normalize_v3(arr)

   Normalize a numpy array of 3 component vectors shape=(n,3).

   :param arr: Array of 3 component vectors.

   :returns: Output array of 3 component vectors.
   :rtype: :py:class:`ndarray`


.. py:function:: MarchingCubes(x, y, z, c, iso, *, showlog = print)

   Marching cubes.

   Use marching cubes algorithm to compute a triangulated mesh of the
   isosurface within the 3D matrix of scalar values C at isosurface value
   ISO. The 3D matrices (X,Y,Z) represent a Cartesian, axis-aligned grid
   specifying the points at which the data C is given. These coordinate
   arrays must be in the format produced by Matlab's meshgrid function.
   Output arguments F and V are the face list and vertex list
   of the resulting triangulated mesh. The orientation of the triangles is
   chosen such that the normals point from the higher values to the lower
   values. Optional arguments COLORS ans COLS can be used to produce
   interpolated mesh face colours. For usage, see Matlab's isosurface.m.
   To avoid Out of Memory errors when matrix C is large, convert matrices
   X,Y,Z and C from doubles (Matlab default) to singles (32-bit floats).

   Originally Adapted for Matlab by Peter Hammer in 2011 based on an
   Octave function written by Martin Helm <martin@mhelm.de> in 2009
   http://www.mhelm.de/octave/m/marching_cube.m

   Revised 30 September, 2011 to add code by Oliver Woodford for removing
   duplicate vertices.

   :param x: X coordinates.
   :param y: Y coordinates.
   :param z: Z coordinates.
   :param c: Data.
   :param iso: Isosurface level.
   :param showlog: Display information. The default is print.

   :returns: * **F** (:py:class:`ndarray`) -- Face list.
             * **V** (:py:class:`ndarray`) -- Vertex list.


.. py:function:: InterpolateVertices(isolevel, p1x, p1y, p1z, p2x, p2y, p2z, valp1, valp2)

   Interpolate vertices.

   :param isolevel: ISO level.
   :param p1x: p1 x coordinate.
   :param p1y: p1 y coordinate.
   :param p1z: p1 z coordinate.
   :param p2x: p2 x coordinate.
   :param p2y: p2 y coordinate.
   :param p2z: p2 z coordinate.
   :param valp1: p1 value.
   :param valp2: p2 value.

   :returns: Interpolated vertices.
   :rtype: :py:class:`ndarray`


.. py:function:: fancyindex(out, var1, ii, jj, kk)

   Fancy index.

   :param out: Input data.
   :param var1: Input data.
   :param ii: i indices.
   :param jj: j indices.
   :param kk: k indices.

   :returns: Output data with new values.
   :rtype: :py:class:`ndarray`


.. py:function:: bitget(byteval, idx)

   Bit get.

   :param byteval: Input value to get bit from.
   :param idx: Position of bit to get.

   :returns: True if not 0, False otherwise.
   :rtype: :py:class:`bool`


.. py:function:: bitset(byteval, idx)

   Bit set.

   :param byteval: Input value to get bit from.
   :param idx: Position of bit to get.

   :returns: Output value with bit set.
   :rtype: :py:class:`int`


.. py:function:: sub2ind(msize, row, col, layer)

   Sub to index.

   :param msize: Tuple with number of rows and columns as first two elements.
   :param row: array of rows.
   :param col: array of columns
   :param layer: array of layers

   :returns: Indices returned.
   :rtype: :py:class:`ndarray`


.. py:function:: ind2sub(msize, idx)

   Index to sub.

   :param msize: Tuple with number of rows and columns as first two elements.
   :param idx: Array of indices.

   :returns: * **row** (:py:class:`ndarray`) -- Row.
             * **col** (:py:class:`ndarray`) -- Column.
             * **layer** (:py:class:`ndarray`) -- Layer.


.. py:function:: GetTables()

   Get tables.

   :returns: A list with edgetable and tritable.
   :rtype: :py:class:`list`


