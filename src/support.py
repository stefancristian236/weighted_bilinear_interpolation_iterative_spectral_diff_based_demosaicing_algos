import numpy as np
import cube_decube

"""
    NOTE: the file needs a better name
"""


"""
    to test out the interpolation algorithms
    take 5 x 5 pixels and mediate them
"""


def reduce_interp(
        hyp_cube_interp : np.ndarray,
        hyp_cube_original : np.ndarray
):

    # extract everu cube sides
    # calculate the new size
    H, W, _ = hyp_cube_interp.shape
    h, w, _ = hyp_cube_original.shape

    pad_h = (h * 5) - H
    pad_w = (w * 5) - W

    padded = np.pad(
        hyp_cube_interp,
        pad_width= ((0, pad_h), (0, pad_w), (0, 0)),
        mode = 'constant',
        constant_values=np.nan
    )

    H_pad, W_pad, C = padded.shape
    new_h, new_w = H_pad // 5, W_pad // 5
    reduced_cube = np.empty((new_h, new_w, C), dtype=padded.dtype)

    # iterate trough each layer and apply median
    for idx in range(C):
        layer_blocks = padded[:, :, idx].reshape(new_h, 5, new_w, 5)
        reduced_cube[:, :, idx] = np.nanmedian(layer_blocks, axis=(1, 3))

    # return the cube
    return reduced_cube


"""
    calculation of S matrix
- go trough each layer
- make the whole layer 0
- decube the image
- sustract all the pixels except the ones from target layer
"""



def extract_S (
        hyp_cube : np.ndarray,
        mars_img : np.ndarray,
        sensor_layout : np.ndarray
) -> np.ndarray:
    h, w = mars_img.shape # extract image size
    bands = hyp_cube.shape[2]
    raw_f = mars_img.astype(np.float64)

    S_matrix = np.zeros((h, w, bands), dtype = np.float64) # createa a blank S matrix is size h x w x 25

    for idx0 in range(bands):
        aux_cube = hyp_cube.copy()
        aux_cube[:, :, idx0] = 0
        aux = cube_decube.decube(aux_cube, sensor_layout)
        S_matrix[:, :, idx0] = raw_f - aux[:h, :w]

    return S_matrix # return it

"""
    matrix m is 1 where there is a pixel
    it the same as S matrix 
    but instead of float values we put 1 on where a pixel is
"""

def extract_m(
        hyp_cube : np.ndarray,
        mars_img : np.ndarray,
        sensor_layout : np.ndarray
) -> np.ndarray:
    h, w = mars_img.shape
    bands = hyp_cube.shape[2]
    # create a blank m matrix     
    m = np.zeros((h, w, bands), dtype = np.float64)

    for idx0 in range(bands):
        aux_cube = np.zeros_like(hyp_cube, dtype = np.float64)
        aux_cube[:, :, idx0] = 1.0
        aux = cube_decube.decube(aux_cube, sensor_layout)
        m[:, :, idx0] = aux[:h, :w]

    return m


def extract_wavelengths(sensor_layout : np.ndarray) -> np.ndarray:
    wl_cube = cube_decube.cube(sensor_layout, sensor_layout).astype(np.float64)
    wl_cube[wl_cube <= 0] = np.nan
    return np.nanmedian(wl_cube, axis=(0, 1))


def calculate_iterations(
        wavelengths : np.ndarray,
        sigma : float = 1.74
) -> np.ndarray:
    wl = np.asarray(wavelengths, dtype = np.float64)
    diff_wl = np.abs(wl[:, None] - wl[None, :])
    N_kl = np.maximum(
        1,
        np.round(np.exp(-(diff_wl - 100.0) / (20.0 * sigma)))
    ).astype(int)
    np.fill_diagonal(N_kl, 1)
    return N_kl