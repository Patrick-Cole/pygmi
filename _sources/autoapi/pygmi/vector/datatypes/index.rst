pygmi.vector.datatypes
======================

.. py:module:: pygmi.vector.datatypes

.. autoapi-nested-parse::

   Vector data types.

   This module contains custom vector data types.



Classes
-------

.. autoapisummary::

   pygmi.vector.datatypes.VoxModel


Module Contents
---------------

.. py:class:: VoxModel

   Voxel Model Data.

   This is the main data structure for voxel data

   .. attribute:: data

      Voxel data.

      :type: :py:class:`numpy masked array`

   .. attribute:: origin

      Origin coordinates as x, y, z

      :type: :py:class:`list`

   .. attribute:: spacing

      Spacing in x, y and z directions.

      :type: :py:class:`list`


