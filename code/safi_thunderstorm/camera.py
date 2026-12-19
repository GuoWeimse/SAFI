"""Camera model: ThunderSTORM's digital-to-photon conversion.

ThunderSTORM's Camera Setup dialog defines how raw camera counts (ADU)
convert to photoelectrons and then to photons:
    photons = (ADU − offset) / gain × QE × sensitivity_factor

In practice the camera parameters are folded into a single gain factor:
    photons = (ADU − offset) / gain

The SAFI pipeline already has cam_gain / cam_sens / cam_qe in its config
(see safi_config.DEFAULTS); this module bridges those keys to the
ThunderSTORM conversion so the MLE fitter (which requires photon counts
for its Poisson likelihood) can work on real camera data.

Usage:
    camera = Camera(offset=100.0, gain=4.56)      # ADU→photon
    photons = camera.to_photons(image_adu)         # (ADU − offset) / gain
    adu = camera.to_digital(photons)               # photons × gain + offset
"""
from __future__ import annotations

import numpy as np
import safi_console  # noqa: F401  GBK console bootstrap


class Camera:
    """Digital↔photon conversion with the ThunderSTORM Camera Setup semantics."""

    def __init__(self, offset=0.0, gain=1.0):
        self.offset = float(offset)
        self.gain = float(gain)
        if self.gain <= 0:
            raise ValueError(f"相机增益必须 > 0，当前 {self.gain}")

    @classmethod
    def from_config(cls, cfg):
        """Build from SAFI config keys (cam_gain, cam_sens, cam_qe...).

        SAFI's cam_gain is the CCD gain (e-/ADU), cam_sens is the
        sensitivity factor, cam_qe the quantum efficiency. ThunderSTORM's
        single gain = cam_gain / (cam_sens * cam_qe) maps ADU directly
        to photons. The offset is 0 by default (ThunderSTORM Camera Setup
        expects the user to specify it; SAFI's background subtraction
        handles it separately).
        """
        gain_adu = float(cfg.get("cam_gain", 1.0))
        sens = float(cfg.get("cam_sens", 1.0))
        qe = float(cfg.get("cam_qe", 1.0))
        offset = float(cfg.get("camera_offset", 0.0))
        effective = gain_adu / max(sens * qe, 1e-12)
        return cls(offset=offset, gain=effective)

    # ------------------------------------------------- ThunderSTORM semantics
    # The plugin does three separate things, and the first version of
    # from_ts_config collapsed them into one and got both the direction and
    # the offset wrong -- it computed (ADU - offset) / photons2adu, which is
    # 12.96x off at the factory 3.6, and 1e4x off with EM gain on because it
    # multiplied by gainEM where the plugin divides:
    #
    #   1. the offset comes off the IMAGE, before filtering
    #      (AnalysisPlugIn.java:238), and the plugin adds back -min rather
    #      than letting a negative image reach the fitter;
    #   2. filtering and fitting then run on that image, in ADU;
    #   3. only the fitted molecule's photometric fields become photons, via
    #      MoleculeDescriptor -> digitalCountsToPhotons (CameraSetupPlugIn.java
    #      :166-172): value * photons2ADU, divided by gainEM when isEmGain,
    #      and no offset -- the offset is already gone from the image.
    #
    # CameraSetupPlugIn also carries adCountsToPhotons/photonsToAdCounts,
    # which do fold the offset in, but nothing in the analysis path calls
    # them; MoleculeDescriptor is the only caller of either conversion.

    @classmethod
    def from_ts_config(cls, ts_cfg):
        """Build from the ``ts_camera_*`` keys, or return None to skip.

        None means "no camera given": the fit runs on raw counts and no unit
        conversion happens, which is what every caller got before this was
        connected.
        """
        if not ts_cfg or "ts_camera_photons_2_adu" not in ts_cfg:
            return None
        photons2adu = float(ts_cfg.get("ts_camera_photons_2_adu", 3.6))
        if not photons2adu > 0:
            return None
        em = bool(ts_cfg.get("ts_camera_em_gain", False))
        gain_em = float(ts_cfg.get("ts_camera_em_gain_value", 100.0))
        if em and not gain_em > 0:
            return None
        cam = cls(offset=float(ts_cfg.get("ts_camera_offset", 0.0)),
                  gain=photons2adu)
        cam.photons2adu = photons2adu
        cam.em_gain = em
        cam.gain_em = gain_em
        return cam

    def _photon_factor(self):
        """digitalCountsToPhotons' multiplier: photons2ADU, /gainEM when EM."""
        factor = float(getattr(self, "photons2adu", self.gain))
        if getattr(self, "em_gain", False):
            factor /= float(getattr(self, "gain_em", 100.0))
        return factor

    def subtract_offset(self, image):
        """AnalysisPlugIn.java:238 -- take the camera base level off the image.

        The plugin then checks for negatives and, if any, shifts the whole
        image up by -min while logging "Camera base level is set higher than
        values in the image!". Reproduced here because the fitter's weights
        are 1/image: a negative pixel makes the weight negative, and
        sqrt(negative) puts a nan into the residuals.
        """
        out = np.asarray(image, float) - self.offset
        low = float(out.min()) if out.size else 0.0
        if low < 0:
            out = out - low
        return out

    def counts_to_photons(self, value):
        """MoleculeDescriptor's DIGITAL -> PHOTON, on an already-offset image."""
        return np.asarray(value, float) * self._photon_factor()

    def photons_to_counts(self, value):
        """The inverse, photonsToDigitalCounts."""
        return np.asarray(value, float) / self._photon_factor()

    def molecule_to_photons(self, molecule):
        """Convert a molecule's photometric fields in place, and report it.

        intensity, offset and bkgstd are the DIGITAL-unit fields
        MoleculeDescriptor converts; x/y/sigma are spatial and untouched.
        """
        factor = self._photon_factor()
        for field in ("intensity", "offset", "bkgstd"):
            value = molecule.get(field)
            if value is not None and np.isfinite(value):
                molecule[field] = float(value) * factor
        return molecule

    def to_photons(self, image):
        """Convert digital counts (ADU) to photons."""
        return (np.asarray(image, float) - self.offset) / self.gain

    def to_digital(self, photons):
        """Convert photons back to digital counts (ADU)."""
        return np.asarray(photons, float) * self.gain + self.offset

    def convert_subimage(self, sub_image, target_units="PHOTON"):
        """Convert a fitting.SubImage in place, Java-style.

        Returns True if the units changed; False if already at target.
        """
        if sub_image.units == target_units:
            return False
        if target_units == "PHOTON":
            sub_image.values = self.to_photons(sub_image.values)
            sub_image.units = "PHOTON"
            return True
        if target_units == "DIGITAL":
            sub_image.values = self.to_digital(sub_image.values)
            sub_image.units = "DIGITAL"
            return True
        raise ValueError(f"不支持的单位: {target_units}")

    def convert_molecule_units(self, molecule, source="PHOTON",
                               target="DIGITAL"):
        """Convert a molecule dict's photon-valued fields to digital."""
        if source == target:
            return molecule
        fields = ("intensity", "offset", "bkgstd")
        for field in fields:
            if field in molecule and np.isfinite(molecule[field]):
                if target == "DIGITAL":
                    molecule[field] = molecule[field] * self.gain + (
                        self.offset if field == "offset" else 0.0)
                else:
                    molecule[field] = (molecule[field]
                                       - (self.offset if field == "offset"
                                          else 0.0)) / self.gain
        return molecule
