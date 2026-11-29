######################################################
######################################################
######################################################


"""
    spectral differense based demosaicing

1. compute sparse channel difference
            delta(k,l) =  i(k) - iWB(k) * m(k) (Hadamard product)
            m(k) - binary mask
                    1 if MSFA(p) = k, where p is in Sk
            m(k) =
                    0, otherwise

2. I(p, k) = IMSFA(p) (p) + ~delta(k,l)
    where ~delta(k,l) = delta(k, l) conv H

    NOTE: Hadamart product -> A[i, j] = B[i,j] * C[i, j]
"""

"""
    build the S matrix
        m is filled with 1 where there is a pixel
        Sk contains the pixels from the k channel
        
        Sk = hyp_cube - hyp_cub(k)0
        where in hyo_cub(k)0, the k layer if filled with 0
        all the other pixels are turned to 0
        only the target layer is intact
        repeat till S is filled
"""


#######################################################
#######################################################
#######################################################

"""
    import libraries and packages
"""

import numpy as np
import bilinear_interpolation as WB
import read_fits
import support
import cube_decube

mars_img , sensor_layout = read_fits.read()

"""
    compute the sparse difference
"""


def sparse_diff(
        hyp_cube : np.ndarray,
        wavelengths: np.ndarray | None = None,
        sigma: float = 1.74
        ) -> np.ndarray:
    
    h, w = mars_img.shape
    bands = hyp_cube.shape[2]
    raw_f = mars_img.astype(np.float64) 

    _S = support.extract_S(hyp_cube, mars_img, sensor_layout)
    _m = support.extract_m(hyp_cube, mars_img, sensor_layout)

    # initial WB estimation
    I_est = WB.interpolate(hyp_cube, sensor_layout)[:h, :w, :].astype(np.float64)

    if wavelengths is not None:
        wl = np.asarray(wavelengths, dtype = np.float64)
        if wl.ndim == 2:
            wl = support.extract_wavelengths(wl)
        if wl.shape != (bands,):
            raise ValueError(f"Expected {bands} wavelengths, got {wl.shape}")
        N_kl = support.calculate_iterations(wl, sigma)
    else:
        N_kl = np.ones((bands, bands), dtype = int)

    n_max = int(N_kl.max())

    for idx0 in range(1, n_max + 1):
        I_prev = I_est.copy()

        for idx1 in range(bands):
            active_k = np.where(N_kl[:, idx1] >= idx0)[0]
            if active_k.size == 0:
                continue

            # sparse diff
            diff_mosaic = raw_f - I_prev[:, :, idx1]
            diff_cube = cube_decube.cube(diff_mosaic, sensor_layout)

            delta_hat = WB.interpolate(diff_cube, sensor_layout)[:h, :w, :]

            # reconstruct
            mask_l = _m[:, :, idx1] == 1.0
            for idx2 in active_k:
                if idx2 == idx1:
                    I_est[mask_l, idx2] = _S[mask_l, idx1]
                else:
                    I_est[mask_l, idx2] = _S[mask_l, idx1] + delta_hat[mask_l, idx2]

    return I_est


def run_pipeline(wavelengths: np.ndarray | None = None):
    hyp_cube = cube_decube.cube(mars_img, sensor_layout)
    im_isd = sparse_diff(hyp_cube, wavelengths=wavelengths)
    return im_isd

if __name__ == '__main__':
    demosaiced_cube = run_pipeline(wavelengths=None)