# -----------------------------------------------------------------------------
# Name:        transforms.py (part of PyGMI)
#
# Author:      Patrick Cole
# E-Mail:      pcole@geoscience.org.za
#
# Copyright:   (c) 2021 Council for Geoscience
# Licence:     GPL-3.0
#
# This file is part of PyGMI
#
# PyGMI is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# PyGMI is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# -----------------------------------------------------------------------------
"""Transforms such as PCA and MNF."""

import os
from collections.abc import Callable, Generator, Iterable

import matplotlib.pyplot as plt
import numexpr as ne
import numpy as np
from numpy.typing import NDArray
from PySide6 import QtWidgets
from sklearn.decomposition import FastICA, IncrementalPCA

from pygmi.misc import BasicModule
from pygmi.raster.datatypes import Data
from pygmi.raster.iodefs import export_raster
from pygmi.raster.misc import lstack
from pygmi.rsense.iodefs import get_data, get_from_rastermeta, set_export_filename


class ICA(BasicModule):
    """
    GUI to perform ICA transform.

    Parameters
    ----------
    parent
        Reference to the parent routine. The default is None.

    """

    def __init__(
        self,
        parent=None,
    ):
        super().__init__(parent)

        self.ev = None

        self.sb_comps = QtWidgets.QSpinBox()
        self.cb_fwdonly = QtWidgets.QCheckBox("Forward Transform Only.")
        self.cb_fitlist = QtWidgets.QCheckBox("Fit PCA to all files.")

        self.setupui()

        # self.resize(500, 350)

    def setupui(self):
        """Set up UI."""
        self.buttonbox.htmlfile = "rsense.dm.pca"
        gl_main = QtWidgets.QGridLayout(self)
        lbl_comps = QtWidgets.QLabel("Number of components:")

        self.cb_fwdonly.setChecked(True)
        self.cb_fitlist.setChecked(True)
        self.cb_fitlist.setVisible(False)
        self.sb_comps.setMaximum(10000)
        self.sb_comps.setMinimum(1)

        self.setWindowTitle("Principal Component Analysis")

        gl_main.addWidget(self.cb_fwdonly, 1, 0, 1, 2)
        gl_main.addWidget(lbl_comps, 2, 0, 1, 1)
        gl_main.addWidget(self.sb_comps, 2, 1, 1, 1)
        gl_main.addWidget(self.cb_fitlist, 3, 0, 1, 2)

        gl_main.addWidget(self.buttonbox, 6, 0, 1, 2)

    def settings(
        self,
        nodialog: bool = False,
    ) -> bool:
        """
        Entry point into item.

        Parameters
        ----------
        nodialog
            Run settings without a dialog. The default is False.

        Returns
        -------
        bool
            True if successful, False otherwise.

        """
        self.ev = None
        tmp = []
        if "Raster" not in self.indata and "RasterFileList" not in self.indata:
            self.showlog("No Satellite Data")
            return False

        if "RasterFileList" in self.indata:
            self.cb_fitlist.setVisible(True)
            if len(self.indata["RasterFileList"][0].bands) > 5:
                self.sb_comps.setValue(5)

        if "Raster" in self.indata:
            indata = self.indata["Raster"]
            self.sb_comps.setMaximum(len(indata))
            if len(indata) > 5:
                self.sb_comps.setValue(5)

        if not nodialog:
            tmp = self.exec()
        else:
            tmp = 1

        if tmp != 1:
            return False

        self.acceptall()

        return True

    def changeoutput(self):
        """Change the interface to reflect whether full calculation is needed."""
        uienabled = not self.cb_fwdonly.isChecked()
        self.sb_comps.setEnabled(uienabled)

    def saveproj(self):
        """Save project data from class."""
        self.saveobj(self.sb_comps)
        self.saveobj(self.cb_fwdonly)
        self.saveobj(self.cb_fitlist)

    def acceptall(self) -> bool:
        """
        Accept option.

        Updates self.outdata, which is used as input to other modules.

        Returns
        -------
        bool
            True if successful, False otherwise.
        """
        ncmps = self.sb_comps.value()
        fitlist = self.cb_fitlist.isChecked()
        fwdonly = self.cb_fwdonly.isChecked()
        flist = []

        if "RasterFileList" in self.indata:
            flist = self.indata["RasterFileList"]

            sensors = [i.sensor for i in flist]
            sensors = list(set(sensors))

            if fitlist is True and len(sensors) > 1:
                self.showlog(
                    "Error: You have more than one sensor type in "
                    "your raster file list directory. Fit list is not"
                    " possible."
                )
                return False

        odata = []

        if "RasterFileList" in self.indata and fitlist is False:
            filename = flist[0].filename
            odir = os.path.join(os.path.dirname(filename), "PCA")

            os.makedirs(odir, exist_ok=True)
            for ifile in flist:
                filename = ifile.filename

                self.showlog("Processing " + os.path.basename(filename))

                dat = get_from_rastermeta(ifile, piter=self.piter, showlog=self.showlog)
                odata, self.ev = pca_calc(
                    dat, ncmps, piter=self.piter, showlog=self.showlog, fwdonly=fwdonly
                )

                ofile = set_export_filename(dat, odir, "pca")

                self.showlog("Exporting " + os.path.basename(ofile))
                export_raster(
                    ofile, odata, drv="GTiff", piter=self.piter, showlog=self.showlog
                )

        elif "RasterFileList" in self.indata and fitlist is True:
            odata, self.ev = pca_calc_fitlist(
                flist, ncmps, piter=self.piter, showlog=self.showlog, fwdonly=fwdonly
            )

        elif "Raster" in self.indata:
            dat = self.indata["Raster"]
            odata, self.ev = ica_calc(
                dat,
                ncmps,
                piter=self.piter,
                showlog=self.showlog,
                fwdonly=self.cb_fwdonly.isChecked(),
            )

        self.outdata["Raster"] = odata
        return True


class MNF(BasicModule):
    """
    GUI to perform MNF transform.

    Parameters
    ----------
    parent
        Reference to the parent routine. The default is None.

    """

    def __init__(
        self,
        parent=None,
    ):
        super().__init__(parent)

        self.ev = None

        self.sb_comps = QtWidgets.QSpinBox()
        self.cb_fwdonly = QtWidgets.QCheckBox("Forward Transform Only.")
        self.rb_noise_diag = QtWidgets.QRadioButton("Noise estimated by diagonal shift")
        self.rb_noise_hv = QtWidgets.QRadioButton(
            "Noise estimated by average of horizontal and vertical shift"
        )
        self.rb_noise_quad = QtWidgets.QRadioButton(
            "Noise estimated by local quadratic surface"
        )

        self.setupui()

    def setupui(self):
        """Set up UI."""
        self.buttonbox.htmlfile = "rsense.dm.mnf"
        gl_main = QtWidgets.QGridLayout(self)
        lbl_comps = QtWidgets.QLabel("Number of components:")

        self.cb_fwdonly.setChecked(True)
        self.sb_comps.setMaximum(10000)
        self.sb_comps.setMinimum(1)
        self.rb_noise_hv.setChecked(True)

        self.setWindowTitle("Minimum Noise Fraction")

        gl_main.addWidget(self.cb_fwdonly, 1, 0, 1, 2)
        gl_main.addWidget(lbl_comps, 2, 0, 1, 1)
        gl_main.addWidget(self.sb_comps, 2, 1, 1, 1)
        gl_main.addWidget(self.rb_noise_hv, 3, 0, 1, 2)
        gl_main.addWidget(self.rb_noise_diag, 4, 0, 1, 2)
        gl_main.addWidget(self.rb_noise_quad, 5, 0, 1, 2)

        gl_main.addWidget(self.buttonbox, 6, 0, 1, 2)

    def settings(
        self,
        nodialog: bool = False,
    ) -> bool:
        """
        Entry point into item.

        Parameters
        ----------
        nodialog
            Run settings without a dialog. The default is False.

        Returns
        -------
        bool
            True if successful, False otherwise.

        """
        self.ev = None
        tmp = []
        if "Raster" not in self.indata and "RasterFileList" not in self.indata:
            self.showlog("No Satellite Data")
            return False

        if (
            "RasterFileList" in self.indata
            and len(self.indata["RasterFileList"][0].bands) > 5
        ):
            self.sb_comps.setValue(5)

        if "Raster" in self.indata:
            indata = self.indata["Raster"]
            self.sb_comps.setMaximum(len(indata))
            if len(indata) > 5:
                self.sb_comps.setValue(5)

        if not nodialog:
            tmp = self.exec()
        else:
            tmp = 1

        if tmp != 1:
            return False

        self.acceptall()

        if not nodialog and self.ev is not None:
            ncmps = self.sb_comps.value()
            xvals = range(1, ncmps + 1)

            plt.figure("Explained Variance")
            plt.subplot(1, 1, 1)
            plt.plot(xvals, self.ev)
            plt.xticks(xvals)
            plt.xlabel("Component")
            plt.ylabel("Explained Variance")
            plt.grid(True)
            plt.tight_layout()

            if hasattr(plt.get_current_fig_manager(), "window"):
                plt.get_current_fig_manager().window.setWindowIcon(
                    self.parent.windowIcon()
                )

            plt.show(block=False)

        return True

    def changeoutput(self):
        """Change the interface to reflect whether full calculation is needed."""
        uienabled = not self.cb_fwdonly.isChecked()
        self.sb_comps.setEnabled(uienabled)

    def saveproj(self):
        """Save project data from class."""
        self.saveobj(self.sb_comps)
        self.saveobj(self.cb_fwdonly)
        self.saveobj(self.rb_noise_diag)
        self.saveobj(self.rb_noise_hv)
        self.saveobj(self.rb_noise_quad)

    def acceptall(self) -> bool:
        """
        Accept option.

        Updates self.outdata, which is used as input to other modules.

        Returns
        -------
        bool
            True if successful, False otherwise.
        """
        if "RasterFileList" in self.indata:
            flist = self.indata["RasterFileList"]
        else:
            flist = None

        ncmps = self.sb_comps.value()
        odata = []

        if self.rb_noise_diag.isChecked():
            noise = "diagonal"
        elif self.rb_noise_hv.isChecked():
            noise = "hv average"
        else:
            noise = "quad"

        if "RasterFileList" in self.indata:
            filename = flist[0].filename
            odir = os.path.join(os.path.dirname(filename), "MNF")

            os.makedirs(odir, exist_ok=True)
            for ifile in flist:
                filename = ifile.filename

                self.showlog("Processing " + os.path.basename(filename))

                dat = get_from_rastermeta(ifile, piter=self.piter, showlog=self.showlog)
                odata, self.ev = mnf_calc(
                    dat,
                    ncmps=ncmps,
                    piter=self.piter,
                    showlog=self.showlog,
                    noisetxt=noise,
                    fwdonly=self.cb_fwdonly.isChecked(),
                )

                ofile = set_export_filename(dat, odir, "mnf")

                self.showlog("Exporting " + os.path.basename(ofile))
                export_raster(
                    ofile, odata, drv="GTiff", piter=self.piter, showlog=self.showlog
                )

        elif "Raster" in self.indata:
            dat = self.indata["Raster"]
            odata, self.ev = mnf_calc(
                dat,
                ncmps=ncmps,
                piter=self.piter,
                showlog=self.showlog,
                noisetxt=noise,
                fwdonly=self.cb_fwdonly.isChecked(),
            )

        self.outdata["Raster"] = odata
        return True


class PCA(BasicModule):
    """
    GUI to perform PCA transform.

    Parameters
    ----------
    parent
        Reference to the parent routine. The default is None.

    """

    def __init__(
        self,
        parent=None,
    ):
        super().__init__(parent)

        self.ev = None

        self.sb_comps = QtWidgets.QSpinBox()
        self.cb_fwdonly = QtWidgets.QCheckBox("Forward Transform Only.")
        self.cb_fitlist = QtWidgets.QCheckBox("Fit PCA to all files.")

        self.setupui()

        # self.resize(500, 350)

    def setupui(self):
        """Set up UI."""
        self.buttonbox.htmlfile = "rsense.dm.pca"
        gl_main = QtWidgets.QGridLayout(self)
        lbl_comps = QtWidgets.QLabel("Number of components:")

        self.cb_fwdonly.setChecked(True)
        self.cb_fitlist.setChecked(True)
        self.cb_fitlist.setVisible(False)
        self.sb_comps.setMaximum(10000)
        self.sb_comps.setMinimum(1)

        self.setWindowTitle("Principal Component Analysis")

        gl_main.addWidget(self.cb_fwdonly, 1, 0, 1, 2)
        gl_main.addWidget(lbl_comps, 2, 0, 1, 1)
        gl_main.addWidget(self.sb_comps, 2, 1, 1, 1)
        gl_main.addWidget(self.cb_fitlist, 3, 0, 1, 2)

        gl_main.addWidget(self.buttonbox, 6, 0, 1, 2)

    def settings(
        self,
        nodialog: bool = False,
    ) -> bool:
        """
        Entry point into item.

        Parameters
        ----------
        nodialog
            Run settings without a dialog. The default is False.

        Returns
        -------
        bool
            True if successful, False otherwise.

        """
        self.ev = None
        tmp = []
        if "Raster" not in self.indata and "RasterFileList" not in self.indata:
            self.showlog("No Satellite Data")
            return False

        if "RasterFileList" in self.indata:
            self.cb_fitlist.setVisible(True)
            if len(self.indata["RasterFileList"][0].bands) > 5:
                self.sb_comps.setValue(5)

        if "Raster" in self.indata:
            indata = self.indata["Raster"]
            self.sb_comps.setMaximum(len(indata))
            if len(indata) > 5:
                self.sb_comps.setValue(5)

        if not nodialog:
            tmp = self.exec()
        else:
            tmp = 1

        if tmp != 1:
            return False

        self.acceptall()

        if not nodialog and self.ev is not None:
            ncmps = self.sb_comps.value()
            xvals = range(1, ncmps + 1)

            plt.figure("Explained Variance")
            plt.subplot(1, 1, 1)
            plt.plot(xvals, self.ev)
            plt.xticks(xvals)
            plt.xlabel("Component")
            plt.ylabel("Explained Variance")
            plt.grid(True)
            plt.tight_layout()

            if hasattr(plt.get_current_fig_manager(), "window"):
                plt.get_current_fig_manager().window.setWindowIcon(
                    self.parent.windowIcon()
                )

            plt.show(block=False)

        return True

    def changeoutput(self):
        """Change the interface to reflect whether full calculation is needed."""
        uienabled = not self.cb_fwdonly.isChecked()
        self.sb_comps.setEnabled(uienabled)

    def saveproj(self):
        """Save project data from class."""
        self.saveobj(self.sb_comps)
        self.saveobj(self.cb_fwdonly)
        self.saveobj(self.cb_fitlist)

    def acceptall(self) -> bool:
        """
        Accept option.

        Updates self.outdata, which is used as input to other modules.

        Returns
        -------
        bool
            True if successful, False otherwise.
        """
        ncmps = self.sb_comps.value()
        fitlist = self.cb_fitlist.isChecked()
        fwdonly = self.cb_fwdonly.isChecked()
        flist = []

        if "RasterFileList" in self.indata:
            flist = self.indata["RasterFileList"]

            sensors = [i.sensor for i in flist]
            sensors = list(set(sensors))

            if fitlist is True and len(sensors) > 1:
                self.showlog(
                    "Error: You have more than one sensor type in "
                    "your raster file list directory. Fit list is not"
                    " possible."
                )
                return False

        odata = []

        if "RasterFileList" in self.indata and fitlist is False:
            filename = flist[0].filename
            odir = os.path.join(os.path.dirname(filename), "PCA")

            os.makedirs(odir, exist_ok=True)
            for ifile in flist:
                filename = ifile.filename

                self.showlog("Processing " + os.path.basename(filename))

                dat = get_from_rastermeta(ifile, piter=self.piter, showlog=self.showlog)
                odata, self.ev = pca_calc(
                    dat, ncmps, piter=self.piter, showlog=self.showlog, fwdonly=fwdonly
                )

                ofile = set_export_filename(dat, odir, "pca")

                self.showlog("Exporting " + os.path.basename(ofile))
                export_raster(
                    ofile, odata, drv="GTiff", piter=self.piter, showlog=self.showlog
                )

        elif "RasterFileList" in self.indata and fitlist is True:
            odata, self.ev = pca_calc_fitlist(
                flist, ncmps, piter=self.piter, showlog=self.showlog, fwdonly=fwdonly
            )

        elif "Raster" in self.indata:
            dat = self.indata["Raster"]
            odata, self.ev = pca_calc(
                dat,
                ncmps,
                piter=self.piter,
                showlog=self.showlog,
                fwdonly=self.cb_fwdonly.isChecked(),
            )

        self.outdata["Raster"] = odata
        return True


def get_noise(
    x2d: NDArray,
    mask: NDArray,
    noisetype: str = "",
    piter: Iterable = iter,
) -> NDArray:
    """
    Calculate noise dataset from original data.

    Parameters
    ----------
    x2d : numpy array
        Input array, of dimension (MxNxChannels).
    mask : numpy array
        mask of dimension (MxN).
    noisetype : str, optional
        Noise type to calculate. Can be 'diagonal', 'hv average' or ''.
        The default is ''.
    piter : function, optional
        Iteration function, used for progress bars. The default is iter.

    Returns
    -------
    ndarray
        W array.

    """
    mask = ~mask

    pbar = piter([1, 2, 3])
    next(pbar)

    if noisetype == "diagonal":
        t1 = x2d[:-1, :-1]
        t2 = x2d[1:, 1:]

        local = {"t1": t1, "t2": t2}
        noise = ne.evaluate("t1-t2", local_dict=local)

        mask2 = mask[:-1, :-1] * mask[1:, 1:]
        noise = noise[mask2]

        ncov = blockwise_cov(noise.T)

    elif noisetype == "hv average":
        t1 = x2d[:-1, :-1]
        t2 = x2d[1:, :-1]
        t3 = x2d[:-1, :-1]
        t4 = x2d[:-1, 1:]

        local = {"t1": t1, "t2": t2, "t3": t3, "t4": t4}

        noise = ne.evaluate("(t1-t2+t3-t4)/2", local_dict=local)

        mask2 = mask[:-1, :-1] * mask[1:, :-1] * mask[:-1, 1:]

        noise = noise[mask2]

        ncov = blockwise_cov(noise.T)  # / 4

    else:
        t1 = x2d[:-2, :-2]
        t2 = x2d[:-2, 1:-1]
        t3 = x2d[:-2, 2:]
        t4 = x2d[1:-1, :-2]
        t5 = x2d[1:-1, 1:-1]
        t6 = x2d[1:-1, 2:]
        t7 = x2d[2:, :-2]
        t8 = x2d[2:, 1:-1]
        t9 = x2d[2:, 2:]

        local = {
            "t1": t1,
            "t2": t2,
            "t3": t3,
            "t4": t4,
            "t5": t5,
            "t6": t6,
            "t7": t7,
            "t8": t8,
            "t9": t9,
        }

        noise = ne.evaluate(
            "(t1-2*t2+t3-2*t4+4*t5-2*t6+t7-2*t8+t9)/9", local_dict=local
        )

        mask2 = (
            mask[:-2, :-2]
            * mask[:-2, 1:-1]
            * mask[:-2, 2:]
            * mask[1:-1, :-2]
            * mask[1:-1, 1:-1]
            * mask[1:-1, 2:]
            * mask[2:, :-2]
            * mask[2:, 1:-1]
            * mask[2:, 2:]
        )

        noise = noise[mask2]

        ncov = blockwise_cov(noise.T)  # / 81

    next(pbar)
    # Calculate evecs and evals
    # nevals, nevecs = np.linalg.eigh(ncov)
    # Ln = np.power(nevals, -0.5)
    # Ln = np.diag(Ln)

    # W1 = np.dot(Ln, nevecs.T)
    # W1 = W1.T
    # ###########################################

    # x = x2d[mask]
    # Pnorm = blockwise_dot(x, W.T)
    # Pnorm = x @ W1.T

    # Calculate SVD
    u, s, v = np.linalg.svd(ncov, full_matrices=False, hermitian=True)

    s_inv_sqrt = np.diag(1.0 / np.sqrt(s + 1e-10))

    u, v = standardise_signs(u, v)

    W = blockwise_dot(u, s_inv_sqrt)

    next(pbar)

    # return nevals, nevecs

    return W


def ica_calc(
    idat: list[Data],
    ncmps: int | None = None,
    showlog: Callable[..., None] = print,
    piter: Iterable = iter,
    fwdonly: bool = True,
) -> tuple[list[Data], NDArray]:
    """
    ICA Calculation.

    Parameters
    ----------
    idat
        List of PyGMI Data.
    ncmps
        Number of components to use for filtering. The default is None. (meaning all).
    showlog
        Function for printing text. The default is print.
    piter
        Iteration function, used for progress bars. The default is iter.
    fwdonly
        Option to perform forward calculation only. The default is True.

    Returns
    -------
    odata : list of Data
        Output list of PyGMI Data. Can be forward or inverse transformed data.
    ev : ndarray
        Explained variance, from PCA.

    """
    x2d = []
    maskall = []

    dat2 = []
    for band in idat:
        if band.data.mask.min() == np.False_:
            dat2.append(band)

    dat = lstack(dat2, piter=piter, commonmask=True, showlog=showlog)

    for j in dat:
        x2d.append(j.data)
        maskall.append(j.data.mask)

    maskall = np.moveaxis(maskall, 0, -1)
    x2d = np.moveaxis(x2d, 0, -1)
    x2dshape = list(x2d.shape)

    for i in dat:
        i.data = None

    mask = maskall[:, :, 0]

    x2d = x2d[~mask]

    ica = FastICA(n_components=ncmps, random_state=42)
    x2 = ica.fit_transform(x2d)

    del x2d
    A = ica.mixing_

    if fwdonly is False:
        showlog("Calculating inverse PCA...")
        x2 = ica.inverse_transform(x2)
    else:
        x2dshape[-1] = ncmps
        maskall = maskall[:, :, :ncmps]
        component_energy = np.sum(A**2, axis=0)
        sorted_idx = np.argsort(component_energy)[::-1]
        x2 = x2[:, sorted_idx]
        A = A[:, sorted_idx]
        component_energy = component_energy[sorted_idx]

    datall = np.zeros(x2dshape, dtype=np.float32)

    datall[~mask] = x2
    datall = np.ma.array(datall, mask=maskall)

    del x2

    if fwdonly:
        odata = [i.copy(resetmeta=True) for i in dat]
        odata = odata[:ncmps]
    else:
        odata = [i.copy() for i in dat]

    for j, band in enumerate(odata):
        band.data = datall[:, :, j]
        if fwdonly is True:
            band.dataid = f"ICA{j + 1} Component Energy {component_energy[j]:.2f}"
    del datall

    return odata, A


def mnf_calc(
    idat: list[Data],
    *,
    ncmps: int | None = None,
    noisetxt: str = "hv average",
    showlog: Callable[..., None] = print,
    piter: Iterable = iter,
    fwdonly: bool = True,
) -> tuple[list[Data], NDArray]:
    """
    MNF Calculation.

    Parameters
    ----------
    idat
        List of PyGMI Data.
    ncmps
        Number of components to use for filtering. The default is None
        (meaning all).
    noisetxt
        Noise type. Can be 'diagonal', 'hv average' or 'quad'. The default is
        'hv average'.
    showlog
        Function for printing text. The default is print.
    piter
        Iteration function, used for progress bars. The default is iter.
    fwdonly
        Option to perform forward calculation only. The default is True.

    Returns
    -------
    odata : list of Data
        Output list of PyGMI Data. Can be forward or inverse transformed data.
    ev : ndarray
        Explained variance, from PCA.

    """
    x2d = []
    maskall = []

    dat2 = []
    for band in idat:
        if band.data.mask.min() == np.False_:
            dat2.append(band)

    dat = lstack(dat2, piter=piter, showlog=showlog, commonmask=True)

    for j in dat:
        x2d.append(j.data)
        maskall.append(j.data.mask)

    maskall = np.moveaxis(maskall, 0, -1)
    x2d = np.moveaxis(x2d, 0, -1)
    x2dshape = list(x2d.shape)

    for i in dat:
        i.data = None

    mask = maskall[:, :, 0]

    showlog("Calculating noise data...")
    W = get_noise(x2d, mask, noisetxt, piter)

    showlog("Calculating MNF...")

    x = x2d[~mask]
    del x2d

    # Pnorm = blockwise_dot(x, W.T)
    Pnorm = blockwise_dot(x, W)
    # Pnorm = x @ W

    pca = IncrementalPCA(n_components=ncmps)

    iold = 0
    showlog("Fitting PCA")
    for i in piter(np.linspace(0, Pnorm.shape[0], 20, dtype=int)):
        if i == 0:
            continue
        pca.partial_fit(Pnorm[iold:i])
        iold = i

    showlog("Calculating PCA transform...")

    x2 = np.zeros((Pnorm.shape[0], pca.n_components_))
    iold = 0
    for i in piter(np.linspace(0, Pnorm.shape[0], 20, dtype=int)):
        if i == 0:
            continue
        x2[iold:i] = pca.transform(Pnorm[iold:i])
        iold = i

    del Pnorm
    ev = pca.explained_variance_
    evr = pca.explained_variance_ratio_

    if fwdonly is False:
        showlog("Calculating inverse MNF...")
        Winv = np.linalg.inv(W)
        P = pca.inverse_transform(x2)
        x2 = blockwise_dot(P, Winv)
        del P
    else:
        x2dshape[-1] = ncmps
        maskall = maskall[:, :, :ncmps]

    datall = np.zeros(x2dshape, dtype=np.float32)
    datall[~mask] = x2
    datall = np.ma.array(datall, mask=maskall)

    del x2

    if fwdonly:
        odata = [i.copy(resetmeta=True) for i in dat[:ncmps]]
    else:
        odata = [i.copy() for i in dat]

    for j, band in enumerate(odata):
        band.data = datall[:, :, j]
        if fwdonly is True:
            band.dataid = f"MNF{j + 1} Explained Variance Ratio {evr[j] * 100:.2f}%"

    del datall

    return odata, ev


def pca_calc(
    idat: list[Data],
    ncmps: int | None = None,
    showlog: Callable[..., None] = print,
    piter: Iterable = iter,
    fwdonly: bool = True,
) -> tuple[list[Data], NDArray]:
    """
    PCA Calculation.

    Parameters
    ----------
    idat
        List of PyGMI Data.
    ncmps
        Number of components to use for filtering. The default is None. (meaning all).
    showlog
        Function for printing text. The default is print.
    piter
        Iteration function, used for progress bars. The default is iter.
    fwdonly
        Option to perform forward calculation only. The default is True.

    Returns
    -------
    odata : list of Data
        Output list of PyGMI Data. Can be forward or inverse transformed data.
    ev : ndarray
        Explained variance, from PCA.

    """
    x2d = []
    maskall = []

    dat2 = []
    for band in idat:
        if band.data.mask.min() == np.False_:
            dat2.append(band)

    dat = lstack(dat2, piter=piter, commonmask=True, showlog=showlog)

    for j in dat:
        x2d.append(j.data)
        maskall.append(j.data.mask)

    maskall = np.moveaxis(maskall, 0, -1)
    x2d = np.moveaxis(x2d, 0, -1)
    x2dshape = list(x2d.shape)

    for i in dat:
        i.data = None

    mask = maskall[:, :, 0]

    x2d = x2d[~mask]

    pca = IncrementalPCA(n_components=ncmps)

    iold = 0
    showlog("Fitting PCA")
    for i in piter(np.linspace(0, x2d.shape[0], 20, dtype=int)):
        if i == 0:
            continue
        pca.partial_fit(x2d[iold:i])
        iold = i

    showlog("Calculating PCA transform...")

    x2 = np.zeros((x2d.shape[0], pca.n_components_))
    iold = 0
    for i in piter(np.linspace(0, x2d.shape[0], 20, dtype=int)):
        if i == 0:
            continue
        x2[iold:i] = pca.transform(x2d[iold:i])
        iold = i

    del x2d
    ev = pca.explained_variance_
    evr = pca.explained_variance_ratio_

    if fwdonly is False:
        showlog("Calculating inverse PCA...")
        x2 = pca.inverse_transform(x2)
    else:
        x2dshape[-1] = ncmps
        maskall = maskall[:, :, :ncmps]

    datall = np.zeros(x2dshape, dtype=np.float32)

    datall[~mask] = x2
    datall = np.ma.array(datall, mask=maskall)

    del x2

    if fwdonly:
        odata = [i.copy(resetmeta=True) for i in dat]
        odata = odata[:ncmps]
    else:
        odata = [i.copy() for i in dat]

    for j, band in enumerate(odata):
        band.data = datall[:, :, j]
        if fwdonly is True:
            band.dataid = f"PCA{j + 1} Explained Variance Ratio {evr[j] * 100:.2f}%"
    del datall

    return odata, ev


def pca_calc_fitlist(
    flist: list[Data],
    ncmps: int | None = None,
    showlog: Callable[..., None] = print,
    piter: Iterable = iter,
    fwdonly: bool = True,
) -> tuple[list[Data], NDArray]:
    """
    PCA Calculation with using list of files in common fit.

    Parameters
    ----------
    flist
        List of PyGMI Data. Can be 2D for multiple files.
    ncmps
        Number of components to use for filtering. The default is None
        (meaning all).
    showlog
        Function for printing text. The default is print.
    piter
        Iteration function, used for progress bars. The default is iter.
    fwdonly
        Option to perform forward calculation only. The default is True.

    Returns
    -------
    odata : list of Data
        Output list of PyGMI Data.Can be forward or inverse transformed data.
    ev : ndarray
        Explained variance, from PCA.

    """
    if isinstance(flist[0], list):
        filename = flist[0][0].filename
    else:
        filename = flist[0].filename

    odir = os.path.join(os.path.dirname(filename), "PCA")
    os.makedirs(odir, exist_ok=True)
    odata = []
    ev = np.array([])

    pca = IncrementalPCA(n_components=ncmps)

    for ifile in flist:
        if isinstance(ifile, list):
            filename = ifile[0].filename
        else:
            filename = ifile.filename

        showlog("Fitting " + os.path.basename(filename))

        dat = get_from_rastermeta(ifile, piter=piter, showlog=showlog)

        x2d = []
        maskall = []

        dat2 = []
        for band in dat:
            if band.data.mask.min() == np.False_:
                dat2.append(band)
        dat = lstack(dat2, piter=piter, commonmask=True, showlog=showlog)

        for j in dat:
            x2d.append(j.data)
            maskall.append(np.ma.getmaskarray(j.data))

        maskall = np.moveaxis(maskall, 0, -1)
        x2d = np.moveaxis(x2d, 0, -1)
        x2dshape = list(x2d.shape)

        mask = maskall[:, :, 0]

        x2d = x2d[~mask]

        # pca = IncrementalPCA(n_components=ncmps)

        iold = 0
        for i in piter(np.linspace(0, x2d.shape[0], 20, dtype=int)):
            if i == 0:
                continue
            pca.partial_fit(x2d[iold:i])
            iold = i

    for ifile in flist:
        if isinstance(ifile, list):
            filename = ifile[0].filename
        else:
            filename = ifile.filename

        showlog("Transforming " + os.path.basename(filename))

        dat = get_from_rastermeta(ifile, piter=piter, showlog=showlog)

        x2d = []
        maskall = []
        dat = lstack(dat, piter=piter, showlog=showlog, commonmask=True)

        for j in dat:
            x2d.append(j.data)
            maskall.append(np.ma.getmaskarray(j.data))

        maskall = np.moveaxis(maskall, 0, -1)
        x2d = np.moveaxis(x2d, 0, -1)
        x2dshape = list(x2d.shape)

        mask = maskall[:, :, 0]

        x2d = x2d[~mask]

        x2 = np.zeros((x2d.shape[0], pca.n_components_))
        iold = 0
        for i in piter(np.linspace(0, x2d.shape[0], 20, dtype=int)):
            if i == 0:
                continue
            x2[iold:i] = pca.transform(x2d[iold:i])
            iold = i

        del x2d
        ev = pca.explained_variance_
        evr = pca.explained_variance_ratio_

        if fwdonly is False:
            showlog("Calculating inverse PCA...")
            x2 = pca.inverse_transform(x2)
        else:
            x2dshape[-1] = ncmps
            maskall = maskall[:, :, :ncmps]

        datall = np.zeros(x2dshape, dtype=np.float32)

        datall[~mask] = x2
        datall = np.ma.array(datall, mask=maskall)

        del x2

        if fwdonly:
            odata = [i.copy(resetmeta=True) for i in dat]
            odata = odata[:ncmps]
        else:
            odata = [i.copy() for i in dat]

        for j, band in enumerate(odata):
            band.data = datall[:, :, j]
            if fwdonly is True:
                band.dataid = f"PCA{j + 1} Explained Variance Ratio {evr[j] * 100:.2f}%"
        del datall

        ofile = set_export_filename(dat, odir, "pca")

        showlog("Exporting " + os.path.basename(ofile))
        export_raster(
            ofile, odata, drv="GTiff", piter=piter, compression="ZSTD", showlog=showlog
        )

    return odata, ev


def _block_slices(
    dim_size: int,
    block_size: int,
) -> Generator:
    """
    Generate slice objects.

    Generator that yields slice objects for indexing into sequential blocks of an
    array along a particular axis.

    from: https://stackoverflow.com/questions/20983882/efficient-dot-products-of-large-memory-mapped-arrays

    Parameters
    ----------
    dim_size
        Dimension size.
    block_size
        Block size.

    Yields
    ------
    slice
        Slice to be used in blockwise_dot.
    """
    count = 0
    while True:
        yield slice(count, count + block_size, 1)
        count += block_size
        if count > dim_size:
            break


def blockwise_cov(A: NDArray) -> NDArray:
    """
    Blockwise covariance.

    Parameters
    ----------
    A
        Matrix.

    Returns
    -------
    ndarray
        Covariance matrix.

    """
    A = A - np.mean(A, axis=1, keepdims=True)
    ncov = blockwise_dot(A, A.T) / (A.shape[1] - 1)

    return ncov


def blockwise_dot(
    A: NDArray,
    B: NDArray,
    max_elements: int = 2**27,
) -> NDArray:
    """
    Compute the dot product of two matrices in a block-wise fashion.

    Only blocks of `A` with a maximum size of `max_elements` will be
    processed simultaneously.

    from : https://stackoverflow.com/questions/20983882/efficient-dot-products-of-large-memory-mapped-arrays

    Parameters
    ----------
    A
        MxN matrix.
    B
        NxO matrix.
    max_elements
        Maximum number of elements in a block. The default is int(2**27).

    Returns
    -------
    ndarray
        Output dot product.

    """
    m, n = A.shape
    n1, o = B.shape

    if n1 != n:
        raise ValueError("matrices are not aligned")

    if A.flags.f_contiguous:
        # prioritize processing as many columns of A as possible
        max_cols = max(1, max_elements // m)
        max_rows = max_elements // max_cols

    else:
        # prioritize processing as many rows of A as possible
        max_rows = max(1, max_elements // n)
        max_cols = max_elements // max_rows

    out = np.empty((m, o), dtype=np.result_type(A, B))

    for mm in _block_slices(m, max_rows):
        out[mm, :] = 0
        for nn in _block_slices(n, max_cols):
            A_block = A[mm, nn].copy()  # copy to force a read
            out[mm, :] += np.dot(A_block, B[nn, :])
            del A_block

    return out


def standardise_signs(
    u: NDArray,
    vh: NDArray,
) -> tuple[NDArray, NDArray]:
    """
    Standardize the signs of U and Vh matrices from SVD.

    Ensures the largest absolute value in each column of U is positive.

    Parameters
    ----------
    u
        U matrix from SVD.
    vh
        Vh matrix from SVD.

    Returns
    -------
    u_std : ndarray
        Standardized U matrix.
    vh_std : ndarray
        Standardized Vh matrix.
    """
    # Find index of max absolute value for each column in U
    max_abs_indices = np.argmax(np.abs(u), axis=0)

    # Get the sign of the elements at those indices
    signs = np.sign(u[max_abs_indices, range(u.shape[1])])

    # Flip signs of U columns and Vh rows
    u_std = u * signs
    vh_std = vh * signs[:, np.newaxis]

    return u_std, vh_std


def _testfn():
    """Test routine."""
    ifile = r"D:\Workdata\PyGMI Test Data\Remote Sensing\Import\hyperion\EO1H1760802013198110KF_1T.ZIP"

    ncmps = 15

    dat = get_data(ifile)

    pmnf, _ = ica_calc(dat, ncmps=ncmps, fwdonly=True)

    for i, dati in enumerate(pmnf):
        plt.figure(dpi=150)
        plt.title(dati.dataid)
        plt.imshow(dati.data)
        plt.colorbar()
        plt.show()


def _testfn2():
    """Test function."""
    import sys

    from matplotlib import rcParams

    from pygmi.rsense.iodefs import ImportData

    rcParams["figure.dpi"] = 150

    ifile = r"D:\Workdata\PyGMI Test Data\Remote Sensing\Import\Sentinel-2\S2A_MSIL2A_20210305T075811_N0214_R035_T35JML_20210305T103519.zip"
    ifile = r"D:\VMS\EnMAP\ENMAP01-____L2A-DT0000002353_20220808T091834Z_003_V010502_20251104T115035Z.tif"

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle(QtWidgets.QStyleFactory.create("Fusion"))

    os.chdir(os.path.dirname(ifile))

    tmp = ImportData()
    tmp.settings()

    dat = tmp.outdata["Raster"]

    tmp = PCA()
    # tmp = MNF()
    tmp.indata["Raster"] = dat
    try:
        tmp.settings()
    except MemoryError:
        print("error")
        return

    outdat = tmp.outdata["Raster"]

    for i, dat in enumerate(outdat):
        plt.subplot(121)
        plt.title(dat.dataid)
        vmin = dat.data.mean() - dat.data.std() * 2
        vmax = dat.data.mean() + dat.data.std() * 2
        plt.imshow(dat.data, vmin=vmin, vmax=vmax)
        plt.show()


def _testfn3():
    """Test function."""
    import sys

    from pygmi.rsense.iodefs import ImportBatch

    idir = r"d:\aster"
    idir = r"D:\VMS\Enmap"
    idir = r"C:\Work\EMIT"
    idir = r"D:\workdata\PyGMI Test Data\Remote Sensing\Import\hyperspectral\hyper"
    os.chdir(idir)

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle(QtWidgets.QStyleFactory.create("Fusion"))

    tmp1 = ImportBatch()
    tmp1.idir = idir
    tmp1.settings()

    dat = tmp1.outdata

    # tmp2 = PCA()
    tmp2 = MNF()
    tmp2.cb_fwdonly.setChecked(False)
    tmp2.indata = dat
    tmp2.settings(True)

    for i in range(5):
        plt.clf()
        plt.imshow(tmp2.outdata["Raster"][i].data)
        plt.colorbar()
        plt.savefig(f"D:\\bandnew{i}.png")
        plt.show()


if __name__ == "__main__":
    _testfn()
