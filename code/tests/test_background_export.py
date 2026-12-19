"""MATLAB diagnostic cells retain detector background arithmetic and frame ids."""
import os
import sys
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.io import loadmat
import safi_io
import safi_detect
import safi_matlab_export as bridge

with tempfile.TemporaryDirectory() as root:
    stack = np.random.default_rng(7).integers(0, 500, size=(505, 8, 9)).astype(np.float32)
    source = os.path.join(root, 'movie.npy')
    np.save(source, stack)
    bridge.export_background(root, source, start=2, stop=503, pixel_nm=106.4,
                             mode='b-c', bkg_mode='insitu', before=2, after=2, ref_n=10)
    expected, first = safi_io.insitu_background(stack, 2, 2)
    temporal = loadmat(os.path.join(root, 'bkg_sub_frame.mat'))['bkg_sub_frame']
    spatial = loadmat(os.path.join(root, 'self_bkg_sub_frame.mat'))['self_bkg_sub_frame']
    assert temporal.shape == (1, 1) and spatial.shape == (2, 1)
    assert np.array_equal(temporal[0, 0], expected[499])
    for i, index in enumerate((0, 499)):
        assert np.array_equal(spatial[i, 0], safi_detect.bandpass(expected[index], 106.4, 'b-c')[1])
print('Background MAT cells match detector arithmetic and 1/500 analysis-frame sampling')
