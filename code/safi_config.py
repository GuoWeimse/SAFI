"""Configuration shared by the step scripts and the GUI.

Each step script used to hardcode its own constants. They now ask here instead,
so one JSON file drives the whole pipeline and the GUI has something to write.

Resolution order for every key:
    1. the JSON file named by the SAFI_CONFIG environment variable
    2. the SAFI_<KEY> environment variable, if set
    3. the built-in default below

Run a script by hand with no environment set and it behaves exactly as before.
"""

from __future__ import annotations

import hashlib
import json
import math
import os

import safi_console

# Done on import rather than in each __main__: every step script and the panel
# import this module, and all of them print characters a GBK console cannot
# encode. Putting it here means a step run straight from a 中文 terminal works
# without PYTHONIOENCODING, which is how it should have worked all along. The
# call is idempotent and never raises, so importing this module stays safe.
safi_console.setup()

DEFAULTS = {
    # data
    "src": r"E:\SAFI\data\high_Conc.Pd",
    "out": "",                       # blank -> ../output next to this file
    "datasets": ["100nmRZ", "PBS_Buffer"],
    # Optional short-name mapping for acquisitions nested below src, written as
    # "name=path;name=path". Paths may be absolute or relative to src.
    "dataset_paths": "100nmRZ=100nmRZ;PBS_Buffer=PBS_Buffer",
    "signal": "100nmRZ",
    "control": "PBS_Buffer",
    # Independent acquisition choices used by the panel and step 5.
    "dataset_structure": "single",      # single | multi
    "control_state": "with_control",    # with_control | without_control
    # Fig.2's optical reference image, chosen by hand on the data page:
    # {dataset: path}. A dataset without one uses mask.tif / mask.tiff /
    # mask.png in its movie folder; with neither, 2c refuses to run
    # (safi_store.reference_image) unless it is in no_mask_datasets.
    "dataset_masks": {},
    # One image for every dataset's Fig.2, chosen with the data page's
    # 「一键选择 mask」: while set it comes before dataset_masks and the movie
    # folders' mask.tif (operator's request 2026-11-05, D-044).
    "global_mask": "",
    # Datasets the operator chose, when 2c was launched without a mask for
    # them, to run without one: Fig.2 is drawn over a blank field (D-039).
    # Set per run by the panel's prompt, never saved with the settings.
    "no_mask_datasets": [],

    # acquisition
    # 50 ms, confirmed against the acquisition settings on 2026-08-07. It was
    # 0.03 here until then, which is wrong by 5/3: every rate this pipeline
    # reports is count / (n_frames * exp_time), so an exposure that is too short
    # inflates every /s figure by 1.667x and shrinks every tau by 0.6x. The key
    # is in step 4's and step 5's STEP_INPUTS, so this edit correctly
    # invalidates every stored kinetics result -- see DECISIONS.md D-001.
    "exp_time": 0.05,
    # What each movie records (NIS text info "Exposure: 100 ms"), written by
    # the data table as "name=seconds;..." (D-052). A dataset listed here
    # counts its times at its own exposure, so movies taken at 50 ms and at
    # 100 ms can share a run; one whose movie records none uses exp_time.
    "dataset_exp_time": "",
    # The datasets whose pixel size differs from pixel_nm, "name=nm;..."
    # (D-068): each movie's own record, or the operator's value for that
    # dataset. A run gives each such group its own pass with its own
    # pixel_nm (one process holds one pixel size: safi_detect reads it at
    # import); a dataset not listed uses pixel_nm. Written by the panel, empty
    # when every dataset agrees with pixel_nm -- so single-size runs are as
    # before.
    "dataset_pixel_nm": "",
    # The Ti2 at 1.0x zoom: 160 nm/px, which those movies record (16 um
    # camera pixel / 100x). At 1.5x they record 106.7 (the calibration slide
    # measured 106.4, D-009). The panel follows what each movie records
    # (D-043), so these stand only when no movie says otherwise; with
    # pixel_auto the pixel is pixel_base / magnification (160 / 1.5 -> 106.7).
    # 106.4 / 1.5 until 2026-11-05, which gave 70.9 nm/px with pixel_auto on
    # (operator's call, D-050).
    "pixel_base": 160.0,
    "magnification": 1.0,
    "pixel_auto": False,
    "pixel_nm": 160.0,
    # The panel fills pixel_nm from the calibration each movie records
    # (NIS-Elements tag 65326) and warns when the two differ by more than 1 %.
    # Typing a pixel size by hand turns this off. Panel-only (D-043).
    "pixel_from_movie": True,
    # CAM_set = [gain, sensitivity, QE] and EM_wave_FP in the group's s3
    "cam_gain": 300.0,
    "cam_sens": 67.12,
    "cam_qe": 0.97,
    "em_wave_nm": 580.0,

    # detection
    "k": 7.0,
    # Optional per-dataset overrides: "10nM=6.5;50nM=7;PBS=8". An omitted
    # name inherits the global k above.
    "dataset_k": "",
    # Per-dataset threshold formula for the ThunderSTORM engine, mirroring
    # dataset_k: "10nM=2*std(Wave.F1);PBS=std(Gauss.F)". The matlab k cannot
    # tune a TS run -- the TS threshold is a formula, not a coefficient --
    # so the per-dataset tunable is the formula itself. An omitted name
    # inherits the global ts_threshold. Matlab runs never read this key.
    "dataset_ts_threshold": "",
    # Per-dataset compound-wavelet order/scale, same mapping syntax, same
    # fallback-to-global rule as dataset_ts_threshold. Only read when the
    # filter is the compound wavelet (the filter type stays global).
    "dataset_ts_wavelet_order": "",
    "dataset_ts_wavelet_scale": "",
    # "kstd" = mean + k*std (iQ_pkfnd_th / _th_seg); "abs" = mean + a fixed
    # count offset (iQ_pkfnd_th_std), which decouples the detection rate from
    # the frame's noise. Orthogonal to use_seg.
    "th_mode": "kstd",
    "th_abs": 500.0,
    "thresholds": [5, 6, 7, 8, 9],
    # 2a's single-pass set (s1's th_all). Empty = only the working threshold
    # k; a list like [5, 6, 7] detects every value in one movie read.
    "detect_thresholds": [],
    # Detection engine: "matlab" (default, zero-change) or "thunderstorm"
    # (the v1.3 port).  TS sub-parameters only take effect when the engine
    # is "thunderstorm"; every default below mirrors the ImageJ plugin's
    # factory settings (safi_thunderstorm/defaults.py is the authority).
    "engine": "matlab",
    # -- TS module selectors ------------------------------------------
    "ts_filter": "compound_wavelet",
    "ts_detector": "local_maximum",
    "ts_estimator": "integrated_symmetric_gaussian",
    "ts_method": "Weighted Least squares",
    "ts_sigma": 1.6,
    "ts_fitting_radius": 3,
    "ts_threshold": "std(Wave.F1)",
    "ts_full_image_fitting": False,
    # -- TS filter parameters (one set; only the selected filter's apply) --
    "ts_wavelet_order": 3,            # Compound wavelet: B-spline order
    "ts_wavelet_scale": 2.0,          # Compound wavelet: scale
    "ts_gauss_sigma": 1.6,            # Gaussian / Lowered Gaussian
    "ts_dog_sigma1": 1.0,             # Difference of Gaussians: σ₁
    "ts_dog_sigma2": 1.6,             # Difference of Gaussians: σ₂
    "ts_dob_size1": 3,                # Difference of Box: size₁
    "ts_dob_size2": 5,                # Difference of Box: size₂
    "ts_box_size": 3,                 # Box filter
    "ts_median_size": 3,              # Median filter
    "ts_median_pattern": "box",       # box | cross
    # -- TS detector parameters --
    "ts_connectivity": 8,             # Local maximum: 4 or 8
    "ts_nms_radius": 1,               # Non-max suppression: radius
    "ts_watershed": False,            # CCC: watershed (not ported yet)
    # -- TS MFA (crowded field) --
    "ts_mfa_enabled": False,
    "ts_mfa_max": 5,
    "ts_mfa_pvalue": 1e-06,
    "ts_mfa_same_intensity": True,
    "ts_mfa_fixed_intensity": False,
    # CrowdedFieldEstimatorUI.java registers expected_intensity with the
    # default "500:2500" (the empty JTextField a few lines below it is only
    # the initial widget text). Read as from:to, and used only when
    # ts_mfa_fixed_intensity is on -- the plugin passes null otherwise.
    "ts_mfa_intensity_range": "500:2500",
    # -- TS Camera Setup --
    "ts_camera_pixel_size": 80.0,     # nm
    "ts_camera_photons_2_adu": 3.6,
    "ts_camera_offset": 414.0,
    "ts_camera_em_gain": False,
    "ts_camera_em_gain_value": 100.0,
    # Which image the ThunderSTORM engine analyses.
    # "raw" (default) hands it the unmodified frame -- what the plugin is
    # designed for: its wavelet filter is the background removal, and this is
    # the only setting under which the Python port reproduces the plugin
    # bit-for-bit (verified 2026-09-18, tools/ts_ab_compare.py: same frame,
    # same factory defaults, 10/10 events matched, position diffs ~1e-14 px).
    # "insitu" hands it SAFI's in-situ background subtracted frame first,
    # clipped at zero because the WLSQ weights cannot take negatives; the
    # temporal subtraction can remove slowly varying illumination a spatial
    # filter cannot, but the clip deflates std(Wave.F1) (52% of pixels forced
    # to zero) and roughly quintuples the candidate count. Measured on 5
    # frames of pd-tio2/ar50 at the plugin defaults:
    #   raw     29 candidates/frame, 0.56 s/frame
    #   insitu 150 candidates/frame, 3.84 s/frame
    # D-020: raw is the default because the branch's contract is plugin
    # equivalence; insitu stays available as the operator's opt-in.
    "ts_input": "raw",           # raw | insitu
    "mask_sz": 13,
    # MATLAB iQ_pkfnd_th_seg: raw frame minus the local mean of the smoothed
    # frame.  a-c remains available as the lower-noise Python alternative.
    "mode": "b-c",
    "fit_method": "matlab",       # matlab | fast
    # How faithfully to copy iQ_pkfnd_th_seg.m's candidate selection.
    # "matlab" reproduces s1 exactly, including the two off-by-ones measured
    # against the real thing: the segment a candidate is judged against is one
    # block off from the one its statistics came from, and the usable band is
    # one pixel narrower at the far edge. On 99 frames of pd-tio2/pbs2 this
    # gives 895/895 and 234/234 of s1's candidates at th=7 and th=8.
    # "fixed" is the self-consistent version and differs for ~3% of them.
    "detect_compat": "matlab",    # matlab | fixed
    # Which matched filter seeds each fit. iQ_autoGaussianSurfML's reflectconv
    # assembles its FFT-order kernel as [f(1:6); zeros(26); f(7:13)], so the
    # kernel array carries g(6) at offset -7 and nothing at +6; the 3x
    # reflection it convolves against then restores the symmetry, and measured
    # on 99 real frames the two settings give identical events and identical
    # fit statistics. "matlab" exists so a strict comparison can transcribe
    # the original rather than argue about it; "symmetric" is the centred
    # kernel the port has always used and stays the default.
    "fit_kernel": "symmetric",    # symmetric | matlab
    # The underlying iQ_autoGaussianSurfML knobs, exposed verbatim. Defaults
    # are the MATLAB source's own constants, so the shipped behaviour is
    # unchanged; they are surfaced because "the algorithm is a black box"
    # was the complaint, not because tuning them is encouraged.
    "fit_sigma_step": 0.3,        # log-spaced sigma scan step (MATLAB 0.3)
    "fit_max_iter": 100,          # lsqcurvefit MaxIter (MATLAB optimset 100)
    "fit_tol": 1e-7,              # refinement convergence tolerance
    "fit_sigma_range": 1.0,       # multiplier on MATLAB's min/max sigma bounds
    # After 2c writes the per-figure MATLAB data packages, invoke the local
    # MATLAB in batch mode once to rebuild every figure as a real .fig.
    # Pure file addition: no scientific number changes. A machine without
    # MATLAB (or without a licence at run time) degrades to the data
    # packages with a console note.
    "auto_matlab_fig": True,
    # num_frame_bkg = [back, forward] in the group's scripts (D-009). Keeping them equal
    # is what makes the in-situ background first-order insensitive to bleaching.
    "bkg_back": 1000,
    "bkg_fwd": 1000,
    # seg_sz in iQ_pkfnd_th_seg: one threshold per block instead of one for the
    # whole frame. On by default to match the shipped MATLAB main path.
    "use_seg": True,
    "seg_row": 10,
    "seg_col": 50,

    # bkg_subtraction = [in situ, 1st-1000 average, last-1000 average]
    #   insitu  rolling +-bkg_back/bkg_fwd window, excluding the frame itself
    #   first   one static reference averaged over the first bkg_ref_n frames
    #   last    the same, over the last bkg_ref_n frames
    #   none    no subtraction at all
    "bkg_mode": "insitu",
    "bkg_ref_n": 1000,
    # s1's mask_whole_im / NN / num_goodpa / Par_frame_select group. True =
    # analyse the whole field (what Python has always done). False = detection
    # only keeps candidates inside the per-dataset analysis ROIs drawn on the
    # NN-frame average that follows the background window.
    "mask_whole_im": True,
    "nn_frames": 100,
    "analysis_rois_by_dataset": {},
    # [start, end] ROI index range (1-based, editor order). [0, 0] = every ROI
    # -- the value the MATLAB ships with; its scripts never read the key.
    "par_frame_select": [0, 0],
    # Which single analysis ROI a pass analyses: 1-based, 0 = all of them as
    # one region. Not a panel field -- the runner sets it, one pass per ROI,
    # so two ROIs give two separate result sets in two folders (2026-10-10).
    "analysis_roi_index": 0,
    # resize_value: sub-pixel factor of the MATLAB drift-aligned 1000-frame
    # background (bkgsub_1000.m). NOT IN EFFECT here -- that background mode
    # is not implemented; kept for script parity and honest documentation.
    "resize_value": 2,

    # drift_corr in the group's scripts. Off by default: the marker pass costs
    # an extra read of the movie, and the events shift by it.
    "use_drift": False,
    # "xcorr" needs no fiducials and is the default; "marker" is the group's
    # method and needs genuinely permanent bright objects in the field;
    # "objects" tracks num_obj bright objects by weighted centroid
    # (dftcorr_weighted_center).
    "drift_method": "xcorr",
    # threshold_dftcorr: the marker-picker peak threshold, in sigmas. 0 = the
    # s1 default round(th_all(1)*0.7), resolved from the working k.
    "threshold_dftcorr": 0.0,
    # dft_seg_num: drift is measured segment by segment and chained, like
    # s2_dft.m -- so huge movies never need the whole pass in memory.
    "dft_seg_num": 4000,
    # num_obj: how many bright objects the "objects" drift method tracks by
    # weighted centroid (dftcorr_weighted_center in the MATLAB).
    "num_obj": 1,
    "drift_stride": 1000,   # measure every Nth frame
    # frames averaged per xcorr sample. Measured noise floor on this data:
    # 20 frames -> 1.04 px, 50 -> 0.39, 100 -> 0.08, 200 -> 0.01. Anything
    # under ~100 measures its own shot noise rather than the stage.
    "drift_block": 200,
    "drift_markers": 2,
    "drift_coords": "",     # "r1,c1, r2,c2" to override the automatic pick
    # Per-dataset manual coordinates. An empty map preserves the legacy shared
    # drift_coords / automatic-marker behaviour.
    "drift_coords_by_dataset": {},
    "drift_xcorr_rois_by_dataset": {},
    "drift_objects_by_dataset": {},
    "drift_xcorr_roi_size_px": 64,
    "drift_xcorr_consistency_px": 0.5,

    # frame range
    "start": 200,
    # -1 = to this movie's own last frame. The substrate and control runs are
    # not the same length, so a fixed number truncates one or overruns the other.
    "stop": -1,
    "sweep_start": 2000,
    "sweep_stop": 3000,
    "survey_stride": 5,

    # event filter -- one enable flag per criterion, like row 1 of FIL
    "use_sigma": True,
    "use_err": True,
    "use_int": True,
    "use_ellip": False,
    "use_ring": False,
    "use_r2": False,        # r2_min is -inf anyway; see the panel's 说明 tab
    "use_sgmxy": False,     # FIL col 9: the sigma_x*sigma_y product window
    "use_sm": False,        # SM_flt: the single-molecule sigma ceiling
    # FIL col 10. When on, sigma and intensity stop being separate AND cuts and
    # become a union: (sigma window AND intensity > sgmint_int) OR
    # (intensity window AND sigma > sgmint_sgm). Off in the shipped FIL.
    "use_sgm_or_int": False,
    "sigma_min": 100.0,
    "sigma_max": 750.0,
    "err_min": 25.0,
    "err_max": 100.0,
    "int_min": 200.0,
    "int_max": float("inf"),
    "ellip_max": 0.8,
    "ring_min": 0.25,
    "r2_min": float("-inf"),
    "sgmxy_min": 0.0,               # FIL(2,9) / FIL(3,9)
    "sgmxy_max": float("inf"),
    "sm_flt": 400.0,                # SM_flt
    "sgmint_sgm": 100.0,            # FIL(2,10)
    "sgmint_int": 900.0,            # FIL(3,10)
    # s3's sgm_flt rows: "sx,sy;sx,sy". Each row overrides the sigma lower
    # bounds for one full filter+figure pass. The default is the group's
    # standard QC pair -- an unfiltered pass (0,0) plus the real cut at
    # 100 nm. Clear it to run a single pass with sigma_min/sigma_max.
    "sgm_flt": "0,0;100,100",
    # FIL_N in s3: frame-index filter [on, min, max]. The MATLAB body was
    # commented out; here it works, and off (the MATLAB default) keeps the
    # numbers identical.
    "use_frame_n": False,
    "frame_n_min": 0,
    "frame_n_max": 1000,
    # D-058/D-059: the events near the sample in the dataset's mask (the
    # optical image Fig.2 is drawn over; safi_sample_mask). "off" by default;
    # "highlight" picks them out on Fig.2 and leaves every number as it is;
    # "keep" keeps only them -- 1c and every step after it then write into a
    # sub-folder of their own, near-sample-<d>nm, as an analysis ROI does,
    # so the results without it stay as they are (safi_store.sample_variant).
    # MATLAB has no such step.
    "sample_mode": "off",
    "sample_near_nm": 300.0,   # how far from a sample pixel still counts as near
    "sample_k_mad": 4.0,       # a sample pixel is this many noise sigmas off

    # figure binning
    "step_size1": 300.0,            # 2D localisation histogram, nm
    "step_pixel_size": 10.0,        # sigma / error histograms, nm
    # s3's fit_max: the upper range (nm) of the Gaussian fitted to the
    # sigma_x histogram. Presentation only -- it draws the red curve, it does
    # not change which events pass.
    "fit_max": 300.0,
    # Fig.2's dots, in MATLAB MarkerSize: the dot is a third of it across,
    # 0.78 pt at least. MATLAB's default 6 (2 pt) covered 42% of rz50's image
    # and hid where events gather; smaller since 2026-10-26 (operator's request,
    # D-036). Presentation only.
    "fig2_marker_size": 3.0,
    # How bright Fig.2's mask is drawn. 1: the dot Fig.2's white point is the
    # mask's own 99.9th percentile, not the 16-bit maximum MATLAB's imshow
    # uses (11-04's mask showed as 31 % grey), and the density Fig.2's grey
    # rods reach 0.8 instead of 0.55. Larger is brighter (operator's request
    # 2026-11-05, D-045). Presentation only.
    "fig2_mask_brightness": 1.0,
    # and its contrast: the greys stretched about the mask's median (dot
    # Fig.2) or raised to this power (the density Fig.2's lines); 1 leaves
    # them as above. Set with the panel's mask editor too (D-046,
    # safi_mask_tone). Presentation only.
    "fig2_mask_contrast": 1.0,

    # super-resolution rendering (iQ_ReconImage). Rendering parameters are
    # presentation, not science, so like the histogram bins above they stay out
    # of every fingerprint -- changing them must not invalidate an event table.
    "use_recon": True,
    "recon_px_nm": 10.64,           # MATLAB precision=10 at 106.4 nm/px
    "recon_mode": "matlab",       # MATLAB 11x11 sigma=1 | precision | fixed
    "recon_fixed_sigma_nm": 30.0,  # fixed mode only; independent Python option
    "regional_roi_state": {},       # persisted Step 6B ROI geometry/editor state

    # laser illumination (s0_Laser_spot_Gaussian_fit). Off by default: it
    # changes every per-particle rate, so it should be a deliberate choice.
    "use_illum_norm": False,
    "illum_min_rel": 0.3,   # drop particles dimmer than this fraction of peak

    # kinetics
    "delta_nm": 100.0,
    "particle_nm": 300.0,
    "n_particles": 300,   # kinetics particle cap; step5 keeps its own 250
    # spatial enrichment: how many random particle placements to compare the
    # real ones against. This is what separates "the control is weak catalysis"
    # from "the control is non-specific false signal" -- a rate says how many
    # events there were, enrichment says whether they cared where the particles
    # are. 200 draws puts a usable 5-95% band on it; the cost is negligible.
    "enrich_draws": 200,
    "enrich_seed": 0,

    # execution
    "workers": 6,
    # mv_seg_num. Auto sizes it from the memory budget; see safi_run.auto_chunk
    "chunk_auto": True,
    "chunk": 250,
    "mem_budget_mb": 16384,
    "log_frames": True,     # step 3: one log line per frame
    "show_figs": True,      # pop the figures a step wrote when it finishes
    # beside every PNG the same figure as <name>.pyzw: zoomable like a MATLAB
    # figure, a double-click opens it in Python (D-055). Files only, no number
    # changes; off still lets the panel's figure window zoom (session cache)
    "save_live_figures": True,

    # --- frozen defaults for steps 5/7/8/9 -------------------------------
    # Declared now even though those steps are not written yet: STEP_INPUTS is
    # part of every fingerprint, so adding a key later would re-hash every
    # stored result.
    "reference_dataset": "100nmRZ",  # single mode automatically uses the sample
    "concentrations": [100.0, 0.0],   # one value per dataset, same order
    "fluorophores": ["RZ", "RZ"],    # one reporter label per dataset
    # The data page's 「当前荧光分子」, re-derived from 启用 on every table
    # change: the one dye the enabled rows carry, "" (全部) when several.
    # Picking one there ticks 启用 on that dye's rows only (D-051); no step
    # reads this key. Was a stored "RZ" that nothing read.
    "active_fluorophore": "",
    # path to the frozen table; only the path lives in the config, never the
    # few hundred coordinate rows. Its identity comes from the content hash in
    # the filename, which step 4 folds into its fingerprint.
    "particle_master": "",
    "particle_pick_percentile": 95.0,
    "particle_min_count": 3,
    "particle_min_sep_px": 6,
    "registration_min_corr": 0.3,
    "trace_threshold_scale": 4.0,
    "trace_min_on": 1,
    "autocorr_min_events": 20,
    # the error bar on the averaged ACF is estimated across particles, so with a
    # handful of them it carries no information about significance
    "autocorr_min_particles": 10,
    "autocorr_max_lag": 40,
    "exp_fit_min_events": 30,
    "langmuir_weighting": "poisson",   # poisson | none; see VERSION.md
    "langmuir_zero_sigma_floor": 1.0,  # counts, keeps sigma finite at v=0
    "langmuir_alpha": 0.05,
    "corr_min_events": 20,
    "corr_time_bin_s": 5.0,
    "corr_max_dt_s": 45.0,
    "corr_distance_bin_um": 1.0,
    "corr_shuffles": 200,        # the MATLAB uses 1, far too few for a null
    "corr_bootstrap": 1000,
    "corr_random_seed": 0,
}

# Config keys that have no panel control yet, because the step that uses them is
# not written. Kept explicit rather than loosening the "the panel covers every
# setting" test: removing a key from here forces adding its control.
PENDING_UI = {
    # reference_dataset left this set on 2026-08-07: it was exempted on the
    # grounds that "the step that uses it is not written", but step 5 has been
    # written for a while -- and never read the key, silently using `signal`
    # instead. The panel now has a control and step 5 refuses when it is empty.
    "langmuir_weighting", "langmuir_zero_sigma_floor", "langmuir_alpha",
}

# --------------------------------------------------------------- fingerprints
#
# Bump a step's number when its *algorithm* changes in a way that alters the
# numbers. Per-step rather than one global version, so editing step 7's plotting
# does not invalidate step 3's event catalogue.
ALGO_VERSION = {
    # step2 3: the band-pass Gaussian is MATLAB's fixed 11x11 (D-054), see step3 9
    "step1": 1, "step2": 3,
    # 2: saves events_fitted + filter_pass, not just the survivors
    # 3: supports independent manual drift markers for each dataset
    # 4: requires three independently verified xcorr ROIs
    # 5: MATLAB-compatible b-c/local-threshold/fitter defaults; Python-only
    #    quality filters are opt-in.
    # 6: drift is decoupled -- 2a saves raw localisations (drift_applied
    #    flag, schema 3); 2b stores the drift table as its own product
    # 7: detect_compat defaults to "matlab" -- the candidate selection now
    #    reproduces iQ_pkfnd_th_seg.m's two off-by-ones, which changes about
    #    3% of candidates. A version 6 product was detected under the old
    #    rule, so it is not interchangeable with a version 7 one.
    # 8: std_b (and so err_x/err_y) evaluates the fitted model on the window's
    #    own grid; version 7 centred it on round(x0) and overstated std_b for
    #    fits 0.5 px or more off the peak pixel -- and their intensity, the
    #    model summed over the window, as it lost less of the spot's tail to
    #    the window edge than it really does. The 2c MATLAB export's
    #    flt_new also drops s3's "diffuse" rows now, as fig_show_v7_4 does.
    # 9: the band-pass Gaussian keeps MATLAB's fixed 11x11 support,
    #    fspecial('gaussian', 11, 100/Pixel_x) (D-054). Version 8 cut it at
    #    5 sigma: the same kernel, so the same numbers bit for bit, between
    #    90.9 and 111.1 nm/px (106.4, 106.7); 7x7 at 160 nm, where the
    #    detection image differed from MATLAB's by up to 3e-5 counts. The
    #    bump makes 1a and step 2 detect once more rather than resume from
    #    checkpoints written with the old kernel; products stay readable.
    "step3": 9,
    "step3a": 9,  # detection/fitting only; drift moved to step3b (2b)
    # 1: the standalone drift table, the s2_dft.m DFT_dr_ave_all equivalent
    "step3b": 1,
    # 2: links every fitted detection and lets the first event's filter status
    #    decide, instead of filtering first and splitting bursts at a marginal
    #    middle frame
    # 3: reports spatial enrichment against randomly placed particles
    # 4: uses the picker's Chebyshev separation for null centres, reports the
    #    randomisation p value, and saves zero-inclusive per-particle counts
    "step4": 4,
    # 2: the paired Wilcoxon runs on the integer on-run counts instead of the
    #    rates. Subtracting two separately-rounded quotients destroyed genuine
    #    ties (29 distinct |differences| became 52), so the tie correction was
    #    partly skipped -- and which ties survived depended on exp_time. See
    #    DECISIONS.md D-005.
    # 3: honours static/none background modes and refuses unsupported drift or
    #    low-quality registration instead of saving invalid paired rates
    # 4: sub-pixel-registers every concentration to the explicit reference and
    #    saves the complete registration with one fixed particle draft
    # 5: registration + fixed draft also run without a control; paired trace
    #    QC remains unchanged when a control is present
    # 6: drift-enabled trace QC follows each raw frame with a bilinear
    #    sub-pixel moving box instead of rejecting the whole step
    # 8: registers drift-stabilised projections after removing broad
    #    concentration-dependent illumination; quality accepts contrast flips
    # 9: combines the drift-stable registration with exact Step-3 provenance
    "step5": 9,
    # 2: validates spots independently in every configured dataset
    "step6": 2, "step6b": 1, "step7": 1, "step8": 1, "step9": 1,
}

# Grouped so the long lists are declared once. Paths are deliberately absent:
# the movie itself enters through its content proxy, so a new drive letter does
# not invalidate anything.
DETECTION_INPUTS = (
    "start", "stop", "k", "dataset_k", "dataset_ts_threshold",
    "dataset_ts_wavelet_order", "dataset_ts_wavelet_scale",
    "detect_thresholds", "th_mode",
    "th_abs", "mask_sz", "mode",
    "fit_method", "detect_compat", "fit_kernel",
    "fit_sigma_step", "fit_max_iter", "fit_tol", "fit_sigma_range",
    "engine", "ts_filter", "ts_detector", "ts_estimator", "ts_method",
    "ts_sigma", "ts_fitting_radius", "ts_threshold", "ts_full_image_fitting",
    "ts_wavelet_order", "ts_wavelet_scale",
    "ts_gauss_sigma", "ts_dog_sigma1", "ts_dog_sigma2",
    "ts_dob_size1", "ts_dob_size2", "ts_box_size",
    "ts_median_size", "ts_median_pattern",
    "ts_connectivity", "ts_nms_radius", "ts_watershed",
    "ts_mfa_enabled", "ts_mfa_max", "ts_mfa_pvalue",
    "ts_mfa_same_intensity", "ts_mfa_fixed_intensity",
    "ts_mfa_intensity_range",
    "ts_camera_pixel_size", "ts_camera_photons_2_adu", "ts_camera_offset",
    "ts_camera_em_gain", "ts_camera_em_gain_value", "ts_input",
    "use_seg", "seg_row", "seg_col",
    "bkg_mode", "bkg_back", "bkg_fwd", "bkg_ref_n",
    "mask_whole_im", "nn_frames", "analysis_rois_by_dataset",
    "par_frame_select",
    "pixel_base", "magnification", "pixel_auto", "pixel_nm",
    "cam_gain", "cam_sens", "cam_qe", "em_wave_nm",
)
# affects filter_pass / filter_reasons, which step 3 persists
FILTER_INPUTS = (
    "use_sigma", "sigma_min", "sigma_max",
    "use_err", "err_min", "err_max",
    "use_int", "int_min", "int_max",
    "use_ellip", "ellip_max",
    "use_ring", "ring_min",
    "use_r2", "r2_min",
    "use_sgmxy", "sgmxy_min", "sgmxy_max",
    "use_sm", "sm_flt",
    "use_sgm_or_int", "sgmint_sgm", "sgmint_int",
    "sgm_flt", "use_frame_n", "frame_n_min", "frame_n_max",
)
# 1c's near-sample settings (D-058/D-059). Not FILTER_INPUTS: step 2's sweep
# counts events without them. The mask they read is an input too, recorded by
# content in near_sample.json rather than here.
SAMPLE_INPUTS = ("sample_mode", "sample_near_nm", "sample_k_mad")
DRIFT_INPUTS = (
    "use_drift", "drift_method", "drift_stride", "drift_block",
    "drift_markers", "drift_coords", "drift_coords_by_dataset",
    "drift_xcorr_rois_by_dataset", "drift_xcorr_roi_size_px",
    "drift_xcorr_consistency_px",
    "threshold_dftcorr", "dft_seg_num", "num_obj", "drift_objects_by_dataset",
)
# step 2 sweeps its own range, so it takes everything in DETECTION_INPUTS
# except the analysis window
_DETECT_NO_RANGE = tuple(x for x in DETECTION_INPUTS if x not in ("start", "stop"))

# Which config keys change a step's *numbers*. Everything else -- workers,
# chunk, memory budget, logging, figure popups, plot binning -- is deliberately
# absent: measured on this data, chunk 100..1200 all gave 11803 events and
# workers 2 vs 6 both gave 258 candidates.
#
# Products are no longer named or validated by these tuples (the fingerprint
# layer was removed). They still feed cfg.fingerprint -- step 2's checkpoint
# key -- and they are the list to consult when deciding what to re-run after
# an edit.
STEP_INPUTS = {
    "step1": ("survey_stride",),
    "step2": ("sweep_start", "sweep_stop", "thresholds",
              *_DETECT_NO_RANGE, *FILTER_INPUTS),
    # 2c filters a 2a product and applies the table 2b measured: which drift
    # settings are live decides which table that is, so the drift keys change
    # 2c's numbers and stay here, exactly as before the split.
    "step3": (*DETECTION_INPUTS, *FILTER_INPUTS, *SAMPLE_INPUTS, *DRIFT_INPUTS),
    # 2a detects and fits only; drift inputs no longer touch its products
    "step3a": (*DETECTION_INPUTS,),
    # 2b measures the drift table from the movie alone, like s2_dft.m
    "step3b": (*DRIFT_INPUTS,),
    # the three particle_* keys were missing: step 4 picks its own centres when
    # no master table is frozen, so they change its output and must be hashed.
    # Adding them here invalidates stored step-4 results, which is correct --
    # the old ones were computed with a different (hardcoded) pick.
    "step4": ("exp_time", "delta_nm", "particle_nm",
              "use_illum_norm", "illum_min_rel",
              "n_particles",
              "particle_pick_percentile", "particle_min_count",
              "particle_min_sep_px", "enrich_draws", "enrich_seed"),
    "step5": ("dataset_structure", "control_state",
              "reference_dataset", "signal", "control",
              "particle_pick_percentile", "particle_min_count",
              "particle_min_sep_px", "registration_min_corr",
              "mask_sz", "bkg_mode", "bkg_back", "bkg_fwd", "bkg_ref_n",
              "exp_time", "trace_threshold_scale", "trace_min_on"),
    # deviates from the frozen spec's empty tuple: step 6 re-reads raw frames
    # and re-subtracts the background, so changing these changes the crops it
    # draws. An empty tuple would silently overwrite the montage.
    "step6": ("bkg_back", "bkg_fwd", "bkg_mode", "bkg_ref_n"),
    "step6b": (),
    "step7": ("autocorr_min_events", "autocorr_min_particles",
              "autocorr_max_lag", "exp_fit_min_events"),
    "step8": ("concentrations", "langmuir_weighting",
              "langmuir_zero_sigma_floor", "langmuir_alpha"),
    "step9": ("corr_min_events", "corr_time_bin_s", "corr_max_dt_s",
              "corr_distance_bin_um", "corr_shuffles", "corr_bootstrap",
              "corr_random_seed"),
}

# Step-to-step edges. "particle_master" is not a step -- its hash comes from the
# frozen table's content and must be supplied by the caller.
UPSTREAM = {
    "step1": [], "step2": [], "step3": [], "step3a": [], "step3b": [],
    "step4": ["step3", "particle_master"],
    "step5": ["step3"],
    "step6": ["step3"],
    "step6b": [],
    "step7": ["step4"], "step8": ["step4"], "step9": ["step4"],
}

# Sentinels for the three float literals JSON cannot represent. inf and -inf are
# real config values here (int_max, r2_min), so this is not hypothetical.
_INF, _NINF, _NAN = "__inf__", "__-inf__", "__nan__"


def _normalise(obj):
    """Make a value canonically JSON-serialisable and hash-stable."""
    if isinstance(obj, dict):
        return {str(k): _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float) or hasattr(obj, "dtype"):
        try:
            f = float(obj)
        except (TypeError, ValueError):
            return str(obj)
        if f != f:
            return _NAN
        if f == float("inf"):
            return _INF
        if f == float("-inf"):
            return _NINF
        # int-valued floats normalise to the int, so 7 and 7.0 hash alike
        return int(f) if f.is_integer() and abs(f) < 2 ** 53 else f
    if isinstance(obj, int) or obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def canonical_json(obj) -> str:
    """Deterministic JSON: sorted keys, no spaces, inf/nan as sentinels.

    Without sort_keys two runs can serialise the same dict differently, and the
    whole fingerprint scheme collapses. Tested in test_fingerprint.py.
    """
    return json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def step_inputs(step: str, cfg=None) -> dict:
    """The config subset that actually changes this step's numbers."""
    src = cfg if cfg is not None else None
    inputs = {k: (src[k] if src is not None and k in src else get(k))
              for k in STEP_INPUTS[step]}
    if "exp_time" in inputs:
        inputs["exp_time"] = _exposure_identity(inputs["exp_time"], src)
    return inputs


def _exposure_identity(base, src=None):
    """``exp_time`` as a step's identity sees it (D-052).

    While every dataset counts at the panel's exposure this is that one
    value, exactly as before the movies' own records were read -- so a run
    whose movies say what the panel says keeps its fingerprint. Once one
    dataset counts at another exposure, those datasets join it by name.
    """
    raw = (src["dataset_exp_time"] if src is not None and "dataset_exp_time" in src
           else get("dataset_exp_time"))
    differ = {}
    for item in str(raw or "").split(";"):
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            continue
        try:
            same = float(value) == float(base)
        except (TypeError, ValueError):
            same = False
        if not same:
            differ[name.strip()] = value.strip()
    return {"default": base, "datasets": differ} if differ else base


def content_proxy(ident: dict) -> dict:
    """The part of a movie identity that enters the hash.

    Path, drive letter and mtime stay out: copying the data to another disk or
    letting a sync tool touch it must not invalidate results.
    """
    if not ident:
        return {}
    keep = ("kind", "n_frames", "first_sha", "last_sha", "shape", "dtype")
    return {k: ident[k] for k in keep if k in ident}


def upstream_hashes(step: str, extra_upstream=None, cfg=None, movie=None) -> dict:
    """Resolved fingerprints of everything this step reads.

    The single source of truth for the dependency edges -- fingerprint() and the
    metadata writer both call this, so the recorded upstream can never disagree
    with the hash that was actually computed.
    """
    ups = {}
    for name in UPSTREAM[step]:
        if name in ALGO_VERSION:
            ups[name] = fingerprint(name, extra_upstream, cfg, movie)
        elif extra_upstream and name in extra_upstream:
            ups[name] = extra_upstream[name]
        else:
            raise ValueError(
                f"{step} 的上游 {name!r} 不是步骤，必须由调用方提供其内容哈希")
    # conditional edge: step 4 only reads step 1's illumination map when the
    # normalisation is switched on. Including it unconditionally would make
    # re-running step 1 invalidate step 4 even with the correction disabled.
    if step == "step4":
        use = (cfg or {}).get("use_illum_norm", get("use_illum_norm"))
        if use:
            ups["step1"] = fingerprint("step1", extra_upstream, cfg, movie)
    return ups


def fingerprint(step: str, extra_upstream=None, cfg=None, movie=None,
                manual=None) -> str:
    """64-hex digest of what actually determines this step's numbers.

    = algorithm version + the numeric config subset + the input movie's content
      proxy + any non-configuration manual input + every upstream fingerprint.

    ``movie`` is the identity dict from movie_identity(); only its content part
    is hashed. Leaving it out would let a replaced data file reuse a stale
    result under an unchanged configuration -- the exact failure this mechanism
    exists to prevent.

    ``extra_upstream`` supplies hashes that are not themselves steps, notably
    ``particle_master``, whose identity comes from the frozen table's content.
    """
    payload = {"step": step, "algo": ALGO_VERSION[step],
               "inputs": step_inputs(step, cfg),
               "movie": content_proxy(movie),
               "manual": manual or {},
               "upstream": upstream_hashes(step, extra_upstream, cfg, movie)}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def detection_fingerprint(movie=None, cfg=None) -> str:
    """Identity of step 3's expensive detector chunks, before filtering/drift.

    Drift is applied only after ``safi_run.run`` returns, and the filters are
    also evaluated afterwards. Including either in the checkpoint key made a
    failed marker choice throw away otherwise identical detector work.

    The ROI group is the same kind of input. It changes the detector only when
    the detector itself is restricted to the ROIs (``mask_whole_im`` off, a
    run outside the panel): the panel always detects the whole field and cuts
    each ROI out from 1c on (``roi_passes``), and NN only feeds the ROI
    editor's preview. So a whole-field key ignores them, and drawing a ROI no
    longer throws away identical detector chunks; with no ROI drawn the key
    is what it always was (operator's call 2026-11-05, D-050).
    """
    src = cfg if cfg is not None else None
    inputs = {k: (src[k] if src is not None and k in src else get(k))
              for k in DETECTION_INPUTS}
    inputs["nn_frames"] = DEFAULTS["nn_frames"]
    if bool(inputs.get("mask_whole_im")):
        inputs["analysis_rois_by_dataset"] = DEFAULTS["analysis_rois_by_dataset"]
        inputs["par_frame_select"] = DEFAULTS["par_frame_select"]
    payload = {"stage": "step3_detection", "algo": ALGO_VERSION["step3"],
               "inputs": inputs, "movie": content_proxy(movie)}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def short(h: str, n: int = 6) -> str:
    return h[:n]


def movie_identity(path: str) -> dict:
    """Cheap, copy-stable identity for an input movie.

    Deliberately not mtime: the data lives on a portable SSD, and copying or
    syncing it rewrites every timestamp without changing a byte -- that would
    invalidate the whole pipeline for no reason. Hashing the first and last
    frame costs about 25 ms, survives a copy, and still catches a replacement.
    The path is recorded but not hashed, so a new drive letter is harmless.
    """
    import hashlib as _h
    import numpy  # noqa: F401  -- imported here to keep the module import light

    def file_sha(p):
        h = _h.sha256()
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    ident = {"path": os.path.abspath(path)}
    if os.path.isfile(path) and path.lower().endswith(".npy"):
        import numpy as _np
        st = os.stat(path)
        # size and mtime are metadata only -- the identity comes from the frame
        # arrays themselves, so the proxy survives a copy
        ident.update(kind="npy", size=st.st_size, mtime_ns=st.st_mtime_ns)
        mm = _np.load(path, mmap_mode="r")
        ident["shape"] = [int(v) for v in mm.shape]
        ident["dtype"] = str(mm.dtype)      # separate, so two dtypes with the
        ident["n_frames"] = int(mm.shape[0])  # same bytes cannot collide
        for tag, i in (("first_sha", 0), ("last_sha", len(mm) - 1)):
            arr = _np.ascontiguousarray(mm[i])
            ident[tag] = _h.sha256(arr.tobytes(order="C")).hexdigest()
        return ident

    import re as _re
    from safi_io import list_frames
    files = list_frames(path)
    files.sort(key=lambda p: [int(t) if t.isdigit() else t
                              for t in _re.split(r"(\d+)", os.path.basename(p))])
    ident.update(kind="folder", n_frames=len(files))
    if files:
        ident["first_sha"] = file_sha(files[0])
        ident["last_sha"] = file_sha(files[-1])
    return ident


def run_metadata() -> dict:
    """Environment, for reproducing a run. Never enters a fingerprint."""
    import platform
    meta = {"python": platform.python_version(),
            "platform": platform.platform()}
    for mod in ("numpy", "scipy", "matplotlib"):
        try:
            meta[mod] = __import__(mod).__version__
        except Exception:
            meta[mod] = None
    return meta


_loaded = None


def _load():
    global _loaded
    if _loaded is not None:
        return _loaded
    cfg = dict(DEFAULTS)
    path = os.environ.get("SAFI_CONFIG")
    if path and os.path.isfile(path):
        # utf-8-sig, not utf-8: Notepad and PowerShell's Set-Content both write
        # a BOM, and json.load rejects it with a confusing error
        with open(path, encoding="utf-8-sig") as fh:
            cfg.update(json.load(fh))
    _loaded = cfg
    return cfg


def effective_pixel(base, mag):
    """Pixel size after extra magnification, rounded the way the panels show it."""
    return round(float(base) / float(mag), 1)


def ts_camera_pixel_nm():
    """The pixel size the ThunderSTORM branch actually runs with, in nm.

    This is the *experiment* calibration (``pixel_nm``: 160 at the Ti2's 1.0x
    zoom, 106.7 at 1.5x, D-043/D-050), not ``ts_camera_pixel_size``. The latter stays at the
    plugin's factory 80.0 because that is what it is -- the value the ImageJ
    Camera Setup dialog ships with, kept so a "restore ThunderSTORM factory
    presets" action has something to restore.

    Two independently editable pixel sizes is the failure this replaces: the
    panel showed 80 while the Python chain converted with 106.4, so changing
    the visible control moved no output, and a Python/ImageJ comparison was
    off by 106.4/80 = 1.33x in every nanometre coordinate before either side
    had done any science. One calibration drives every branch -- Python, the
    MATLAB-compatible export, the TS export and the generated ImageJ macro.

    A historical file that carries its own calibration is a separate case:
    read it with its own value and flag the disagreement rather than silently
    reinterpreting it.
    """
    return float(get("pixel_nm"))


def _dataset_k_sets(raw=None):
    """Parse ``name=k`` / ``name=k1,k2`` into per-dataset threshold lists."""
    value = get("dataset_k") if raw is None else raw
    out = {}
    for item in str(value or "").split(";"):
        item = item.strip()
        if not item:
            continue
        name, sep, numbers = item.partition("=")
        name = name.strip()
        parts = [p.strip() for p in numbers.replace("，", ",").split(",")
                 if p.strip()]
        if not sep or not name or not parts or name in out:
            raise ValueError(f"数据集阈值格式错误: {item!r}"
                             "（应为 名称=k 或 名称=k1,k2，多项用分号）")
        try:
            thresholds = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"数据集 {name} 的阈值 k 必须是数字") from exc
        if any(not math.isfinite(t) or t <= 0 for t in thresholds):
            raise ValueError(f"数据集 {name} 的阈值 k 必须是大于 0 的有限数")
        out[name] = thresholds
    return out


def dataset_k_overrides(raw=None):
    """Parse ``name=k;name=k`` into validated per-dataset overrides.

    A comma list keeps its first value here: this is the *working* threshold
    downstream steps read events_th{k} with; the whole set belongs to
    thresholds_for_dataset.
    """
    return {name: values[0] for name, values in _dataset_k_sets(raw).items()}


def _float_list(raw):
    """A threshold set as a list of floats, from a list or a '5.7,6' string.

    A bare string used to be iterated character-by-character, so '5.7,6'
    died with a cryptic ``could not convert string to float: '.'``.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = raw.replace("，", ",").split(",")
    return [float(x) for x in raw if str(x).strip()]


def thresholds_for_dataset(dataset, cfg_dict=None):
    """The threshold set 2a runs for one dataset in a single pass.

    Priority: the dataset's own override (``A=5,7`` in dataset_k), then the
    global detect_thresholds list, then the single working k. The working k
    is always part of the set -- downstream steps load events_th{working k},
    and a set that omitted it would strand them.
    """
    source = cfg_dict or {}
    sets = _dataset_k_sets(source.get("dataset_k")
                           if "dataset_k" in source else None)
    name = str(dataset)
    if name in sets:
        values = list(sets[name])
    else:
        listed = _float_list(
            source.get("detect_thresholds")
            if "detect_thresholds" in source else get("detect_thresholds"))
        values = listed or [k_for_dataset(dataset, cfg_dict)]
    working = float(k_for_dataset(dataset, cfg_dict))
    if working not in values:
        values.append(working)
    return values


def k_for_dataset(dataset, cfg_dict=None):
    """Detection threshold for one dataset, falling back to global ``k``."""
    source = cfg_dict or {}
    overrides = dataset_k_overrides(source.get("dataset_k")
                                    if "dataset_k" in source else None)
    value = overrides.get(str(dataset), source.get("k", get("k")))
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("阈值 k 必须是大于 0 的有限数")
    return value


def _dataset_mapping_value(raw, dataset):
    """One dataset's value from a ``名称=值;`` mapping string, or None."""
    name = str(dataset)
    for item in str(raw or "").split(";"):
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        if sep and key.strip() == name:
            value = value.strip()
            return value or None
    return None


def pixel_for(dataset, cfg_dict=None):
    """The pixel size (nm) one dataset is analysed at (D-068).

    Its entry in ``dataset_pixel_nm`` when it has one (its movie's record or
    a value set for it), otherwise the run's pixel size -- ``pixel_nm``, or
    ``pixel_base / magnification`` with ``pixel_auto`` -- exactly as
    ``get("pixel_nm")`` gives it.
    """
    source = cfg_dict if cfg_dict is not None else {}
    raw = (source.get("dataset_pixel_nm") if "dataset_pixel_nm" in source
           else get("dataset_pixel_nm"))
    value = _dataset_mapping_value(raw, dataset)
    if value is None:
        if "pixel_nm" in source:
            auto = source.get("pixel_auto")
            if str(auto).lower() in ("1", "true", "yes", "on"):
                try:
                    value = effective_pixel(source.get("pixel_base"), source.get("magnification"))
                except (TypeError, ValueError, ZeroDivisionError):
                    value = None
            else:
                value = source.get("pixel_nm")
        else:
            value = get("pixel_nm")
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"数据集 {dataset} 的像元尺寸必须是大于 0 的有限数")
    return value


def ts_threshold_for_dataset(dataset, cfg_dict=None):
    """The ThunderSTORM threshold formula for one dataset, or None.

    ``dataset_ts_threshold`` uses the same ``名称=值;`` mapping syntax as
    ``dataset_k``. None means "no override": the caller falls back to the
    global ``ts_threshold`` (or the detector's factory default). Formulas
    cannot contain ``;`` or ``=`` -- ThunderSTORM's formula grammar has
    neither -- so the mapping stays unambiguous.
    """
    source = cfg_dict or {}
    raw = (source.get("dataset_ts_threshold")
           if "dataset_ts_threshold" in source else get("dataset_ts_threshold"))
    return _dataset_mapping_value(raw, dataset)


def exp_time_for(dataset, cfg_dict=None):
    """The exposure (s) one dataset's frames are counted in (D-052).

    Its movie's own record, which the data table writes into
    ``dataset_exp_time`` (``名称=秒;``), and ``exp_time`` for a dataset whose
    movie records none. Every rate is count / (frames x this) and every time
    frames x this, so datasets taken at different exposures each convert
    with their own.
    """
    source = cfg_dict or {}
    raw = (source.get("dataset_exp_time") if "dataset_exp_time" in source
           else get("dataset_exp_time"))
    value = _dataset_mapping_value(raw, dataset)
    if value is None:
        value = source.get("exp_time") if "exp_time" in source else get("exp_time")
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"数据集 {dataset} 的曝光时间必须是大于 0 的有限数")
    return value


def ts_wavelet_for_dataset(dataset, cfg_dict=None):
    """(order, scale) overrides for the compound-wavelet filter, or Nones.

    ``dataset_ts_wavelet_order`` / ``dataset_ts_wavelet_scale`` use the same
    ``名称=值;`` mapping as dataset_k. A value of None means "inherit the
    global ts_wavelet_order / ts_wavelet_scale". The overrides only matter
    when the filter is the compound wavelet; the filter type itself stays
    global.
    """
    source = cfg_dict or {}
    out = []
    for key in ("dataset_ts_wavelet_order", "dataset_ts_wavelet_scale"):
        raw = (source.get(key) if key in source else get(key))
        out.append(_dataset_mapping_value(raw, dataset))
    order_raw, scale_raw = out
    order = int(float(order_raw)) if order_raw else None
    scale = float(scale_raw) if scale_raw else None
    return order, scale


def get(key, default=None):
    """Value for ``key``, honouring SAFI_CONFIG then SAFI_<KEY> then the default."""
    cfg = _load()
    env = os.environ.get("SAFI_" + key.upper())
    if env is not None:
        ref = cfg.get(key, default)
        try:
            if isinstance(ref, bool):
                return env.strip().lower() in ("1", "true", "yes", "on")
            if isinstance(ref, int) and not isinstance(ref, bool):
                return int(float(env))
            if isinstance(ref, float):
                return float(env)
            if isinstance(ref, list):
                return json.loads(env)
        except (ValueError, json.JSONDecodeError):
            pass
        return env
    # derived here rather than in _load so that SAFI_MAGNIFICATION and
    # SAFI_PIXEL_BASE are honoured; an explicit SAFI_PIXEL_NM still wins,
    # because the env branch above returns before reaching this point
    if key == "pixel_nm" and get("pixel_auto"):
        return effective_pixel(get("pixel_base"), get("magnification"))
    return cfg.get(key, default if default is not None else DEFAULTS.get(key))


def update(values):
    """Change settings for the rest of this process, as read through get().

    Only the 2c preview does this: one process stays alive while its window
    is open and refilters on every edit. A pipeline step reads its settings
    once, and module-level copies (step3_events.EXP_TIME, ...) keep the
    values loaded first -- which is why the preview passes only the values
    its window edits.
    """
    _load().update(values)


def resolve_out_dir(src, out):
    """Resolve an explicit output folder; blank means the data root itself
    (MATLAB ``data_output`` semantics: one flat folder the user chooses)."""
    value = str(out or "").strip()
    if value:
        return os.path.abspath(value)
    source = str(src or "").strip()
    if not source:
        raise ValueError("实验根目录和输出目录不能同时为空")
    return os.path.abspath(source)


#: analysis_rois_by_dataset key for the batch default ROI. "*" cannot be a
#: Windows folder name, so it can never collide with a dataset.
BATCH_ROI_KEY = "*"


def analysis_rois_for_dataset(dataset, cfg_dict=None):
    """The selected analysis-ROI list for one dataset, or None = whole image.

        mask_whole_im=True means the whole field. Otherwise the dataset's own
        ROIs, or else the batch default (key ``BATCH_ROI_KEY``); Par_frame_select
        picks the [start, end] index range (1-based, editor
        order); [0, 0] keeps every ROI, matching the MATLAB default.
    """
    source = cfg_dict or {}

    def value(key):
        return (source[key] if key in source else get(key))

    if bool(value("mask_whole_im")):
        return None
    mapping = value("analysis_rois_by_dataset") or {}
    if isinstance(mapping, str):
        mapping = json.loads(mapping)
    # A dataset's own ROIs win; otherwise the batch default under BATCH_ROI_KEY
    # -- one batch of samples usually shares one field of view, so drawing it
    # once covers every concentration (2026-10-10)
    rois = list(mapping.get(str(dataset), []) or []) or list(
        mapping.get(BATCH_ROI_KEY, []) or [])
    if not rois:
        raise ValueError(
            f"数据集 {dataset!r} 开了分析区域（mask_whole_im=0），但它既没有单独"
            "画的 ROI，也没有本批默认 ROI；请在「分析区域」卡点「画 ROI…」"
            f"（选「本批全部样品」或「只用于 {dataset}」），或勾选「整幅图像分析」")
    start, end = (int(x) for x in (value("par_frame_select") or [0, 0]))
    if start > 0 or end > 0:
        lo = max(1, start) - 1
        hi = end if end >= start else len(rois)
        rois = rois[lo:hi]
        if not rois:
            raise ValueError("Par_frame_select 选中的 ROI 区间为空")
    index = int(value("analysis_roi_index") or 0)
    if index > 0:
        if index > len(rois):
            raise ValueError(
                f"数据集 {dataset!r} 只有 {len(rois)} 个 ROI，没有第 {index} 个")
        rois = [rois[index - 1]]
    return rois


def analysis_roi_passes(cfg_dict=None):
    """How many per-ROI passes the batch needs: 0 = whole field, else n.

    Each ROI is analysed on its own, so every sample of the batch has to have
    the same number of them -- pass i is "ROI i" for all of them, which is
    what lets a cross-sample step (concentration fit, pairing) compare like
    with like. Different counts are refused rather than guessed at.
    """
    source = dict(cfg_dict or {})
    source["analysis_roi_index"] = 0
    datasets = [str(d) for d in (source.get("datasets") or get("datasets")
                                 or [])]
    counts = {}
    for dataset in datasets:
        rois = analysis_rois_for_dataset(dataset, source)
        if rois is None:
            return 0
        counts[dataset] = len(rois)
    if not counts:
        return 0
    if len(set(counts.values())) > 1:
        raise ValueError(
            "每个 ROI 单独分析，同一批样品的 ROI 个数必须相同（第 i 轮就是各样品"
            "的第 i 个 ROI）：" + "，".join(f"{d} {n} 个" for d, n in counts.items()))
    return next(iter(counts.values()))


def drift_threshold(cfg_dict=None):
    """threshold_dftcorr resolved. An explicit positive value wins; otherwise
    the s1 default round(th_all(1)*0.7), taken from the working k."""
    source = cfg_dict or {}
    raw = float(source.get("threshold_dftcorr")
                if "threshold_dftcorr" in source else get("threshold_dftcorr"))
    if raw > 0:
        return raw
    return float(round(0.7 * float(source.get("k") if "k" in source
                                    else get("k"))))


def out_dir():
    """Output folder shared by scripts and the GUI."""
    return resolve_out_dir(get("src"), get("out"))


def parse_sgm_flt(raw=None):
    """Parse s3's sgm_flt rows ``"sx,sy;sx,sy"`` into [[sx, sy], ...].

    Empty text means a single pass with the plain sigma_min/sigma_max bounds.
    """
    value = get("sgm_flt") if raw is None else raw
    rows = []
    for chunk in str(value or "").replace("，", ",").replace("；", ";").split(";"):
        parts = [p.strip() for p in chunk.split(",") if p.strip()]
        if not parts:
            continue
        if len(parts) != 2:
            raise ValueError("sgm_flt 每行必须是两个数（σx下限,σy下限），行间用分号")
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except ValueError as exc:
            raise ValueError("sgm_flt 的每个值都必须是数字") from exc
    return rows


def event_filter(sigma_row=None):
    """The filter dict in the shape safi_detect.apply_filter expects.

    ``sigma_row`` is one parsed sgm_flt row (sx, sy): it overrides the sigma
    lower bounds per axis for this pass, the way s3 writes each row into
    FIL(2,1)/FIL(2,2) before a filter+figure pass.
    """
    slo, shi = float(get("sigma_min")), float(get("sigma_max"))
    flt = {
        "sigma_nm": (slo, shi),
        "err_nm": (float(get("err_min")), float(get("err_max"))),
        "intensity": (float(get("int_min")), float(get("int_max"))),
        "max_ellipticity": float(get("ellip_max")),
        "min_r2": float(get("r2_min")),
        "min_ring_ratio": float(get("ring_min")),
        "sgmxy": (float(get("sgmxy_min")), float(get("sgmxy_max"))),
        "sm_flt": float(get("sm_flt")),
        "sgm_or_int": (float(get("sgmint_sgm")), float(get("sgmint_int"))),
        "frame_n": (float(get("frame_n_min")), float(get("frame_n_max"))),
        "enabled": {
            "sigma": bool(get("use_sigma")),
            "err": bool(get("use_err")),
            "intensity": bool(get("use_int")),
            "ellipticity": bool(get("use_ellip")),
            "ring_ratio": bool(get("use_ring")),
            "r2": bool(get("use_r2")),
            "sgmxy": bool(get("use_sgmxy")),
            "sm": bool(get("use_sm")),
            "sgm_or_int": bool(get("use_sgm_or_int")),
            "frame_n": bool(get("use_frame_n")),
        },
    }
    if sigma_row is not None:
        flt["sigma_x_nm"] = (float(sigma_row[0]), shi)
        flt["sigma_y_nm"] = (float(sigma_row[1]), shi)
    return flt


def dump(path):
    """Write the current effective configuration, for the record."""
    cfg = dict(_load())
    cfg["pixel_nm"] = get("pixel_nm")     # the derived value, not the stored one
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
