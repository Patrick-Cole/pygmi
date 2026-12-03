pygmi.pfmod.datatypes
=====================

.. py:module:: pygmi.pfmod.datatypes

.. autoapi-nested-parse::

   Class for potential field modelling data types.



Classes
-------

.. autoapisummary::

   pygmi.pfmod.datatypes.LithModel


Module Contents
---------------

.. py:class:: LithModel

   Lithological Model Data.

   This is the main data structure for the modelling program

   .. attribute:: mlut

      colour table for lithologies

      :type: :py:class:`dictionary`

   .. attribute:: numx

      number of columns per layer in model

      :type: :py:class:`int`

   .. attribute:: numy

      number of rows per layer in model

      :type: :py:class:`int):`

   .. attribute:: numz

      number of layers in model

      :type: :py:class:`int`

   .. attribute:: dxy

      dimension of cubes in the x and y directions

      :type: :py:class:`float`

   .. attribute:: d_z

      dimension of cubes in the z direction

      :type: :py:class:`float`

   .. attribute:: lith_index

      3D array of lithological indices.

      :type: :py:class:`numpy array`

   .. attribute:: xrange

      minimum and maximum x coordinates

      :type: :py:class:`list`

   .. attribute:: yrange

      minimum and maximum y coordinates

      :type: :py:class:`list`

   .. attribute:: zrange

      minimum and maximum z coordinates

      :type: :py:class:`list`

   .. attribute:: griddata

      dictionary of Data classes with raster data

      :type: :py:class:`dictionary`

   .. attribute:: custprofx

      custom profile x coordinates

      :type: :py:class:`dictionary`

   .. attribute:: custprofy

      custom profile y coordinates

      :type: :py:class:`dictionary`

   .. attribute:: profpics

      profile pictures

      :type: :py:class:`dictionary`

   .. attribute:: lith_list

      list of lithologies

      :type: :py:class:`dictionary`

   .. attribute:: lith_list_reverse

      reverse lookup for lith_list

      :type: :py:class:`dictionary`

   .. attribute:: mht

      height of magnetic sensor

      :type: :py:class:`float`

   .. attribute:: ght

      height of gravity sensor

      :type: :py:class:`float`

   .. attribute:: gregional

      gravity regional correction

      :type: :py:class:`float`


   .. py:method:: lithold_to_lith(nodtm = False, pbar = None)

      Transfers an old lithology to the new one, using update parameters.

      :param nodtm: Flag for a DTM. The default is False.
      :param pbar: Progressbar. The default is None.



   .. py:method:: dtm_to_lith(pbar = None)

      Assign the DTM to the model.

      This means creating nodata values in areas above the DTM. These values
      are assigned a lithology of -1.

      :param pbar: Progressbar. The default is None.



   .. py:method:: init_grid(data)

      Initialize raster variables in the Data class.

      :param data: Masked array containing raster data.

      :returns: PyGMI raster dataset.
      :rtype: :py:class:`Data`



   .. py:method:: init_calc_grids()

      Initialize mag and gravity from the model.



   .. py:method:: is_modified(modified=True)

      Update modified flag.

      :param modified: Flag for whether the lithology has been modified. The default is
                       True.
      :type modified: :py:class:`bool`, *optional*



   .. py:method:: update(cols, rows, layers, utlx, utly, utlz, dxy, d_z, mht = -1, ght = -1, usedtm = True, pbar=None)

      Update the local variables for the LithModel class.

      :param cols: Number of columns per layer in model.
      :param rows: Number of rows per layer in model.
      :param layers: Number of layers in model.
      :param utlx: Upper top left (NW) x coordinate.
      :param utly: Upper top left (NW) y coordinate.
      :param utlz: Upper top left (NW) z coordinate.
      :param dxy: Dimension of cubes in the x and y directions.
      :param d_z: Dimension of cubes in the z direction.
      :param mht: Height of magnetic sensor. The default is -1.
      :param ght: Height of gravity sensor. The default is -1.
      :param usedtm: Flag to use a DTM. The default is True.
      :param pbar: Progressbar. The default is None.



   .. py:method:: update_lithlist()

      Update lith_list from local variables.



   .. py:method:: update_lith_list_reverse()

      Update the lith_list reverse lookup.

      It must be run at least once before using lith_list_reverse.




