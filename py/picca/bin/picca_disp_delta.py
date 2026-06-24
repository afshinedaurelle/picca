#!/usr/bin/env python
"""Displace delta forests using a CoLoRe/Gadget displacement field."""

import argparse
import configparser
import glob
import logging
import os
import struct
import time
import multiprocessing
from multiprocessing import shared_memory
from dataclasses import dataclass

import numpy as np
import fitsio
from scipy.interpolate import RegularGridInterpolator

from picca import constants, io
from picca.data import DeltaDisp
from picca.delta_extraction.utils import ABSORBER_IGM

module_logger = logging.getLogger("picca.disp_delta")


@dataclass
class WorkerState:
    interpolator: RegularGridInterpolator | None = None
    cosmo: object | None = None
    lambda_abs: float | None = None
    boxsize: float | None = None
    _shm: shared_memory.SharedMemory | None = None


WORKER_STATE: WorkerState | None = None


def displace_delta(delta_filename,
                   z_min_qso=0,
                   z_max_qso=10,
                   pool=None):
    """Read a delta file and a displacement field, then return displaced deltas."""
    deltas = io.read_delta_file(delta_filename,
                                z_min_qso=z_min_qso,
                                z_max_qso=z_max_qso)

    if len(deltas) == 0:
        return []
    
    return pool.map(_displace_single_delta, deltas)


def _write_displacement_tables(out_hdul, hdul_original, displaced_deltas):
    """Write displacement extensions with same structure as DELTA (N_forests, N_wavelengths)."""
    # Check if file is ImageHDU format
    if 'DELTA' not in hdul_original:
        module_logger.warning("DELTA extension not found. Skipping displacement tables.")
        return

    # Read file structure from original FITS
    delta_grid = hdul_original['DELTA'].read()
    metadata = hdul_original['METADATA'].read()
    lambda_grid = hdul_original['LAMBDA'].read()
    log_lambda_grid = np.log10(lambda_grid)

    n_forests = len(metadata)
    n_wavelengths = delta_grid.shape[1]

    # Create displacement grids with same shape as DELTA
    z_disp_grid = np.full((n_forests, n_wavelengths), np.nan, dtype=np.float32)
    ra_disp_grid = np.full((n_forests, n_wavelengths), np.nan, dtype=np.float32)
    dec_disp_grid = np.full((n_forests, n_wavelengths), np.nan, dtype=np.float32)
    r_comov_disp_grid = np.full((n_forests, n_wavelengths), np.nan, dtype=np.float32)

    # Create mapping from los_id to displaced delta
    disp_map = {d.los_id: d for d in displaced_deltas}

    # Fill grids by matching metadata LOS_ID with displaced deltas
    for i, meta in enumerate(metadata):
        los_id = int(meta['LOS_ID'])
        if los_id in disp_map:
            d = disp_map[los_id]
            # Find positions in wavelength grid using searchsorted
            log_lambda_index = np.searchsorted(log_lambda_grid, d.log_lambda)
            # Fill grid at these positions
            z_disp_grid[i, log_lambda_index] = d.z_disp
            ra_disp_grid[i, log_lambda_index] = d.ra_disp
            dec_disp_grid[i, log_lambda_index] = d.dec_disp
            r_comov_disp_grid[i, log_lambda_index] = d.r_comov_disp

    # Write grids as extensions
    out_hdul.write(z_disp_grid,
                   header={'BUNIT': 'dimensionless'},
                   extname='Z_DISP')
    out_hdul.write(ra_disp_grid,
                   header={'BUNIT': 'rad'},
                   extname='RA_DISP')
    out_hdul.write(dec_disp_grid,
                   header={'BUNIT': 'rad'},
                   extname='DEC_DISP')
    out_hdul.write(r_comov_disp_grid,
                   header={'BUNIT': 'Mpc'},
                   extname='R_COMOV_DISP')


def _make_displacement_grid(disp, ids, Ngrid):
    """Reshape displacement array into a 3D grid."""
    disp = np.asarray(disp, dtype=np.float32)
    ids = np.asarray(ids, dtype=np.int64)
    if ids.min() == 1 and ids.max() == Ngrid**3:
        ids = ids - 1

    grid = np.zeros((Ngrid**3, 3), dtype=np.float32)
    grid[ids] = disp
    return grid.reshape((Ngrid, Ngrid, Ngrid, 3))


def _build_displacement_interpolator(disp_grid, boxsize, Ngrid):
    """Build RegularGridInterpolator for the displacement field."""
    if disp_grid.ndim == 2 and disp_grid.shape[1] == 3:
        disp_grid = disp_grid.reshape((Ngrid, Ngrid, Ngrid, 3))

    x = np.linspace(-boxsize/2, boxsize/2, Ngrid, endpoint=False)
    return RegularGridInterpolator((x, x, x), disp_grid,
                                   bounds_error=False,
                                   fill_value=0.0)


def _load_displacement_field(disp_paths):
    """Read Gadget-1 displacement files once and return the grid metadata."""
    pos_list, ids_list = [], []
    header = None
    npart_total = 0
    for path in disp_paths:
        header, pos, ids = _read_gadget1_file(path)
        pos_list.append(pos)
        ids_list.append(ids)
        npart_total += sum(header["npart"])

    pos = np.concatenate(pos_list)
    ids = np.concatenate(ids_list)

    del pos_list, ids_list

    Ngrid = _infer_ngrid(header, npart_total)
    boxsize = float(header['boxsize'])

    # Recover LPT initial grid (see CoLoRe:density.c)
    iprime, ix = np.divmod(ids, Ngrid)
    ix = ix.astype(np.uint16)
    iz, iy = np.divmod(iprime, Ngrid)
    del iprime
    iy = iy.astype(np.uint16)
    iz = iz.astype(np.uint16)
    deltax = boxsize / Ngrid

    #pos_init = np.zeros(pos.shape, dtype=np.float32)
    #pos_init[:, 0] = deltax * ix
    #pos_init[:, 1] = deltax * iy
    #pos_init[:, 2] = deltax * iz
    pos[:, 0] -= deltax * ix
    pos[:, 1] -= deltax * iy
    pos[:, 2] -= deltax * iz

    del ix, iy, iz
    """
    # Displacement field
    disp = pos - pos_init

    # Observer at center of box
    pos_obs = boxsize * 0.5 * np.ones(3)
    for i in range(3):
        pos_init[:, i] -= pos_obs[i]
    """
    disp_grid = _make_displacement_grid(pos, ids, Ngrid)
    return disp_grid, boxsize, Ngrid


def _infer_ngrid(header, npart_total):
    """Infer the LPT grid size Ngrid.

    npartTotal in the header can be unreliable (observed = 0 for some
    large mocks due to a writer bug). Prefer npartTotal if it gives a
    perfect cube; otherwise fall back to the sum of npart over all files
    passed in disp_paths (npart_total), which must then be a perfect cube.
    """
    candidates = []
    npt = header.get('npartTotal', (0,)*6)[1]
    if npt > 0:
        candidates.append(npt)
    if npart_total > 0:
        candidates.append(npart_total)

    for n in candidates:
        Ngrid = int(np.rint(n**(1./3.)))
        if Ngrid**3 == n:
            return Ngrid

    raise ValueError(
        f"Could not infer Ngrid: npartTotal={npt}, "
        f"sum(npart over disp_paths)={npart_total} -- "
        f"neither is a perfect cube. Check 'disp files' covers all "
        f"snapshot files of the mock."
    )


def _create_shared_pool(lambda_abs, cosmo, disp_grid, boxsize, Ngrid):
    """Create a multiprocessing Pool that shares the displacement grid."""
    disp_grid = np.asarray(disp_grid, dtype=np.float32, order='C')
    shm = shared_memory.SharedMemory(create=True, size=disp_grid.nbytes)
    shm_array = np.ndarray(disp_grid.shape, dtype=disp_grid.dtype, buffer=shm.buf)
    shm_array[:] = disp_grid

    init_args = (lambda_abs, cosmo, shm.name,
                 disp_grid.shape, str(disp_grid.dtype), boxsize, Ngrid)
    pool = multiprocessing.Pool(initializer=_init_worker, initargs=init_args)
    return pool, shm


def _init_worker(lambda_abs, cosmo, shm_name, shape, dtype_str, boxsize, Ngrid):
    """Initialize worker state with a shared interpolator and cosmology.

    The displacement grid is provided via a shared memory block so workers
    don't allocate their own independent copies.
    """
    global WORKER_STATE

    shm = shared_memory.SharedMemory(name=shm_name)
    dtype = np.dtype(dtype_str)
    disp_grid = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    interpolator = _build_displacement_interpolator(disp_grid, boxsize, Ngrid)
    WORKER_STATE = WorkerState(
        interpolator=interpolator,
        cosmo=cosmo,
        lambda_abs=lambda_abs,
        boxsize=boxsize,
        _shm=shm,
    )


def _displace_single_delta(delta):
    """Displace a single delta forest using worker state."""
    if WORKER_STATE is None:
        raise RuntimeError("Worker state is not initialized")

    z = 10**delta.log_lambda / WORKER_STATE.lambda_abs - 1.0
    r_comov = WORKER_STATE.cosmo.get_r_comov(z)

    x = r_comov * np.cos(delta.dec) * np.cos(delta.ra)
    y = r_comov * np.cos(delta.dec) * np.sin(delta.ra)
    z_cart = r_comov * np.sin(delta.dec)

    pos = np.vstack([x, y, z_cart]).T

    # Check for pixels outside box before mod
    out_of_box = np.any(np.abs(pos) >= WORKER_STATE.boxsize * 0.5, axis=1)
    if out_of_box.any():
        fraction = out_of_box.sum() / len(out_of_box)
        module_logger.warning(f"Fraction of pixels out of box: {fraction:.3f}")

    disp = WORKER_STATE.interpolator(pos)
    pos_disp = pos - disp  # Subtract displacement for BAO reconstruction

    r_comov_disp = np.linalg.norm(pos_disp, axis=1)
    dec_disp = np.arcsin(pos_disp[:, 2] / r_comov_disp)
    ra_disp = np.arctan2(pos_disp[:, 1], pos_disp[:, 0])
    ra_disp[ra_disp < 0] += 2 * np.pi

    z_disp = WORKER_STATE.cosmo.distance_to_redshift(r_comov_disp)

    return DeltaDisp(
        delta.los_id,
        delta.ra,
        delta.dec,
        delta.z_qso,
        delta.plate,
        delta.mjd,
        delta.fiberid,
        delta.log_lambda,
        delta.weights,
        delta.cont,
        delta.delta,
        delta.order,
        delta.ivar,
        delta.exposures_diff,
        delta.mean_snr,
        delta.mean_reso,
        delta.mean_z,
        delta.resolution_matrix,
        delta.mean_resolution_matrix,
        delta.mean_reso_pix,
        z_disp=z_disp,
        ra_disp=ra_disp,
        dec_disp=dec_disp,
        r_comov_disp=r_comov_disp,
    )


def _read_gadget1_file(path):
    """Read a Gadget-1 snapshot file (header read via markers, data blocks
    read directly via npart since fortran 4-byte markers overflow for
    files > 4GB)."""
    with open(path, 'rb') as f:
        # Header (small block, markers are reliable)
        block_size = struct.unpack("I", f.read(4))[0]
        header_data = f.read(block_size)
        f.read(4)

        header = {}
        header["npart"] = struct.unpack("6I", header_data[0:24])
        header["mass"] = struct.unpack("6d", header_data[24:72])
        header["time"], header["redshift"] = struct.unpack("2d", header_data[72:88])
        header["flag_sfr"], header["flag_feedback"] = struct.unpack("2i", header_data[88:96])
        header["npartTotal"] = struct.unpack("6I", header_data[96:120])
        header["flag_cooling"], header["num_files"] = struct.unpack("2i", header_data[120:128])
        header["boxsize"], header["omega0"], header["omegaLambda"], header["hubble"] = \
            struct.unpack("4d", header_data[128:160])

        npart = sum(header["npart"])

        # POS: skip leading 4-byte marker, read raw npart*3*4 bytes, skip trailing marker
        f.read(4)
        pos = np.frombuffer(f.read(npart * 3 * 4), dtype=np.float32).reshape((npart, 3))
        f.read(4)

        # skip vel block entirely
        f.seek(npart * 3 * 4 + 8, 1)

        # IDS: same
        f.read(4)
        ids = np.frombuffer(f.read(npart * 8), dtype=np.uint64)
        f.read(4)

        return header, pos, ids


def main(cmdargs=None):
    """Displace delta forests using a displacement snapshot."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Displace delta forests using a displacement snapshot'
    )
    parser.add_argument('config_file', type=str, default=None,
                        help='Configuration file')
    args = parser.parse_args(cmdargs)

    t0 = time.time()

    print('Loading configuration...')
    config = configparser.ConfigParser()
    config.optionxform = lambda option: option
    config.read(args.config_file)
    print('Configuration loaded.')

    t_load = time.time()
    module_logger.info(f"Configuration loaded in {t_load - t0:.1f}s")

    out_dir = config.get('general', 'out dir')
    os.makedirs(out_dir, exist_ok=True)

    absorber_igm = config.get('data', 'absorber IGM', fallback='LYA')
    lambda_abs = constants.ABSORBER_IGM[absorber_igm]

    cosmo = constants.Cosmo(
        Om=config.getfloat('general', 'fid Om', fallback=0.31457),
        Or=config.getfloat('general', 'fid Or', fallback=7.97505418919554e-05),
        Ok=config.getfloat('general', 'fid Ok', fallback=0.0),
        wl=config.getfloat('general', 'fid wl', fallback=-1.0),
    )

    disp_paths = config.get('displacement', 'disp files').split()

    # Get list of delta files
    if config.has_option('data', 'delta file'):
        delta_files = [config.get('data', 'delta file')]
    elif config.has_option('data', 'delta dir'):
        delta_dir = config.get('data', 'delta dir')
        delta_files = sorted(glob.glob(os.path.join(delta_dir, '*.fits')) +
                             glob.glob(os.path.join(delta_dir, '*.fits.gz')))
    else:
        raise ValueError("In section [data], either 'delta file' or 'delta dir' must be specified")

    module_logger.info(f"Found {len(delta_files)} delta files to process")
    print(f"Found {len(delta_files)} delta files to process")

    pool = None
    shm = None
    if len(delta_files) > 0:
        disp_grid, boxsize, Ngrid = _load_displacement_field(disp_paths)
        pool, shm = _create_shared_pool(lambda_abs, cosmo, disp_grid, boxsize, Ngrid)
        del disp_grid  # Free main process memory after copying to shared memory

    try:
        # Process each delta file
        for i, delta_file in enumerate(delta_files):
            module_logger.info(
                f"Processing {i+1}/{len(delta_files)}: {os.path.basename(delta_file)}")

            displaced = displace_delta(
                delta_file,
                pool=pool
            )

            # Write output FITS with only three extra displacement tables
            out_file = os.path.join(out_dir, f"{os.path.basename(delta_file)[:-8]}_disp.fits.gz")
            hdul = fitsio.FITS(delta_file)
            out_hdul = fitsio.FITS(out_file, 'rw', clobber=True)

            # Copy all existing HDUs from input
            for j in range(len(hdul)):
                if j == 0:
                    out_hdul.write(None)  # Primary HDU
                else:
                    hdu = hdul[j]
                    data = hdu.read()
                    header = hdu.read_header()
                    out_hdul.write(data, header=header, extname=hdu.get_extname())

            _write_displacement_tables(out_hdul, hdul, displaced)
            out_hdul.close()
            hdul.close()
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        if shm is not None:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

    t1 = time.time()
    module_logger.info(f"Total time elapsed: {t1-t0:.1f}s")
    module_logger.info("Done")


if __name__ == '__main__':
    main()
