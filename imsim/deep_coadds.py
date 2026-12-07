"""
Interface to Rubin deep_coadds
"""
from collections import namedtuple
import numpy as np
import pandas as pd
import galsim
from galsim.config import (InputLoader, RegisterInputType, RegisterValueType,
                           GetAllParams, GetInputObj)
import lsst.daf.butler as daf_butler
import lsst.geom


__all__ = ["DeepCoadds", "DeepCoaddLoader", "DeepCoaddData"]


GridKey = namedtuple('GridKey', ['tract', 'patch', 'band'])


class DeepCoadds:
    """
    This class serves as the access point for deep_coadd information
    obtained via butler queries.  It caches PSF, wcs, visit, and noise
    information in order to minimize the number of butler.get calls.
    """
    def __init__(self, repo, collection, skymap_name, data_ids=None,
                 dstype="deep_coadd"):
        """
        Parameters
        ----------
        repo : str
            Name of the data repo.
        collection : str
            Collection containeing the deep_coadds.
        skymap_name : str
            Name of the skymap to use, e.g., "lsst_cells_v2".
        data_ids: list
            List of data_ids (dicts) for identifying deep_coadds to simulate.
        dstype : str
            The dataset type of the cell-based coadds.  Default: "deep_coadd".
        """
        self.repo = repo
        self.collection = collection
        self.skymap_name = skymap_name
        self.skymap = self.butler.get("skyMap", skymap=skymap_name)
        self.data_ids = data_ids
        self.dstype = dstype
        self._psf_cache = {}
        self._grid_cache = {}
        self._wcs_cache = {}
        self._num_visits = {}
        self._noise_var = {}

    @property
    def butler(self):
        return daf_butler.Butler(self.repo, collections=[self.collection])

    def get(self, index=None, data_id=None):
        """Return the deep_coadd using the index of the self.data_ids list,
        or if provided, using the data_id.
        """
        if (data_id, index) == (None, None):
            return None
        if data_id is None and index >= 0 and index < len(self.data_ids):
            data_id = self.data_ids[index]
        my_data_id = data_id.copy()
        my_data_id['skymap'] = self.skymap_name
        deep_coadd = self.butler.get(self.dstype, **my_data_id)

        # Fill in various cached quantities to avoid repeated butler
        # gets.
        wcs_key = data_id['tract'], data_id['patch']
        if wcs_key not in self._wcs_cache:
            self._wcs_cache[wcs_key] = galsim.AstropyWCS(wcs=deep_coadd.fits_wcs)

        grid_key = GridKey(data_id['tract'], data_id['patch'], data_id['band'])
        self._num_visits[grid_key] = self.num_visits_per_cell(deep_coadd)
        self._grid_cache[grid_key] = deep_coadd.grid, deep_coadd.psf
        self._noise_var[grid_key] \
            = np.var(deep_coadd.noise_realizations[0].array)

        return deep_coadd

    def getBandpass(self, band):
        passband = self.butler.get('standard_passband', band=band)
        lut = galsim.LookupTable(passband['wavelength'],
                                 passband['throughput'],
                                 interpolant='linear')
        bp = galsim.Bandpass(lut, wave_type='nm').withZeropoint('AB').thin()
        return bp

    def getWcs(self, data_id):
        key = data_id['tract'], data_id['patch']
        if key not in self._wcs_cache:
            self.get(data_id=data_id)  # This will fill the cache.
        return self._wcs_cache[key]

    def getPSF(self, celestial_coord, band):
        """Return the cell coadd PSF, evaluated at the center of
        the cell containing this sky position.
        """
        ra = celestial_coord.ra / galsim.degrees
        dec = celestial_coord.dec / galsim.degrees
        grid_key, cell_index, x, y = self._get_cache_keys(ra, dec, band)
        data_id = dict(tract=grid_key.tract, patch=grid_key.patch,
                       band=grid_key.band)
        grid, psf = self._grid_cache[grid_key]

        # xy offsets for the current grid.
        x_offset = grid.bbox.start.x
        y_offset = grid.bbox.start.y

        # Access the cached cell PSFs.
        psf_key = grid_key, cell_index
        if psf_key not in self._psf_cache:
            # Evaluate PSF at cell center.  This is based on
            # https://github.com/lsst/source_injection/blob/w.2026.38/python/lsst/source/injection/inject_engine.py#L705
            x0 = ( (x // grid.cell_shape.x) * grid.cell_shape.x
                   + grid.cell_shape.x/2 + x_offset )
            y0 = ( (y // grid.cell_shape.y) * grid.cell_shape.y
                   + grid.cell_shape.y/2 + y_offset )
            psf_array = psf.compute_kernel_image(x=x0, y=y0).array
            wcs = self.getWcs(data_id)
            self._psf_cache[psf_key] = galsim.InterpolatedImage(
                galsim.Image(psf_array), wcs=wcs)
        return self._psf_cache[psf_key]

    def getNumVisits(self, celestial_coord, band):
        ra = celestial_coord.ra / galsim.degrees
        dec = celestial_coord.dec / galsim.degrees
        grid_key, cell_index, _, _ = self._get_cache_keys(ra, dec, band)
        i = int(cell_index.i)
        j = int(cell_index.j)
        return self._num_visits[grid_key][(i, j)]

    def getNoiseVar(self, tract, patch, band):
        grid_key = GridKey(tract, patch, band)
        return self._noise_var[grid_key]

    def _get_cache_keys(self, ra, dec, band):
        # Find the tract, patch for this location.
        sky_coords = lsst.geom.SpherePoint(
            lsst.geom.Angle(ra*lsst.geom.degrees),
            lsst.geom.Angle(dec*lsst.geom.degrees)
        )
        tract_info = self.skymap.findTract(sky_coords)
        tract = tract_info.getId()
        patch = tract_info.findPatch(sky_coords).getSequentialIndex()
        grid_key = GridKey(tract, patch, band)
        data_id = dict(tract=grid_key.tract, patch=grid_key.patch,
                       band=grid_key.band)
        if grid_key not in self._grid_cache:
            self.get(data_id=data_id)
        grid, _ = self._grid_cache[grid_key]

        # xy offsets for the current grid.
        x_offset = grid.bbox.start.x
        y_offset = grid.bbox.start.y

        # Get cell_index for the requested location.
        wcs = self.getWcs(data_id)
        x, y = wcs.toImage(ra, dec, units='degrees')
        cell_index = grid.index_of(x=x + x_offset, y=y + y_offset)
        return grid_key, cell_index, x, y

    @staticmethod
    def num_visits_per_cell(deep_coadd):
        df0 = deep_coadd.provenance.contributions.to_pandas()
        num_visits = {}
        for i, j in sorted(set(zip(df0['cell_i'], df0['cell_j']))):
            df = df0.query(f"cell_i == {i} and cell_j == {j}")
            num_visits[(i, j)] = sum(df['overlap_fraction'])
        return num_visits


class DeepCoaddLoader(InputLoader):
    """
    Load the deep_coadds input object.  Here's an example yaml entry:

    input.deep_coadds:
        repo: dp2
        collection: dp2
    """
    def __init__(self):
        super().__init__(init_func=DeepCoadds, takes_logger=True,
                         use_proxy=False)
        self.deep_coadd_list = None

    def getKwargs(self, config, base, logger):
        logger.debug("Get kwargs for DeepCoadds")
        req = {
            "repo": str,
            "collection": str,
        }
        opt = {
            "skymap_name": str,
            "dstype": str,
            "deep_coadd_list_file": str,
            "butler_query": str,
        }
        params, _ = GetAllParams(config, base, req=req, opt=opt)
        deep_coadd_list_file = params.get("deep_coadd_list_file", None)
        repo = params['repo']
        collection = params['collection']
        dstype = params.get("dstype", "deep_coadd")

        columns = ["band", "tract", "patch"]
        if self.deep_coadd_list is None and deep_coadd_list_file is not None:
            df = pd.read_parquet(deep_coadd_list_file)
            self.deep_coadd_list = [dict(zip(columns, row))
                                    for row in zip(*[df[_] for _ in columns])]
        else:
            # Make a list of all available deep_coadds subject to
            # the butler_query constraint.
            where = params.get("butler_query", "")
            butler = daf_butler.Butler(repo, collections=[collection])
            refs = butler.query_datasets(dstype, where=where, limit=None)
            logger.info("Found %s deep_coadds.", len(refs))
            self.deep_coadd_list = [
                dict( [ (key, ref.dataId[key]) for key in columns ] )
                for ref in refs
            ]
            self.deep_coadd_list.sort(
                key=lambda x: (x['tract'], x['patch'], x['band'])
            )

        kwargs = {
            "repo": repo,
            "collection": collection,
            "skymap_name": params.get("skymap", "lsst_cells_v2"),
            "data_ids": self.deep_coadd_list,
            "dstype": dstype,
        }
        safe = True
        return kwargs, safe


def DeepCoaddData(config, base, value_type):
    deep_coadds = GetInputObj('deep_coadds', config, base, 'DeepCoaddData')
    num_coadds = len(deep_coadds.data_ids)

    req = { 'field': str }
    params, safe = GetAllParams(config, base, req=req)
    field = params['field']
    if field == 'ncoadds':
        return num_coadds, safe

    coadd_num = base['coadd_num']
    assert (coadd_num >= 0 and coadd_num < num_coadds)
    data_id = deep_coadds.data_ids[coadd_num]

    val = value_type(data_id.get(field, None))

    return val, safe


RegisterInputType('deep_coadds', DeepCoaddLoader())
RegisterValueType('DeepCoaddData', DeepCoaddData, [int, str],
                  input_type='deep_coadds')
