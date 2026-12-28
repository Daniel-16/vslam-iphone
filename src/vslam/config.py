from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class SlamConfig:
    # Processing
    process_width: int = 640
    seed: int = 0
    max_frames: int | None = None

    # Feature tracking
    max_features: int = 300
    feature_quality: float = 0.01
    min_feature_distance: float = 8.0  # pixels at process_width=640, scaled
    klt_window: int = 21
    klt_max_level: int = 3
    klt_fb_threshold: float = 1.0

    # PnP
    pnp_reproj_threshold: float = 3.0
    pnp_min_inliers: int = 10
    pnp_iterations: int = 200

    # Initialization
    init_min_points: int = 60
    init_min_parallax_deg: float = 1.5
    init_max_reproj_px: float = 3.0
    init_min_frames: int = 3
    init_min_pixel_motion: float = 4.0  # median displacement to attempt init
    init_essential_threshold_px: float = 1.5
    init_max_homography_inlier_ratio: float = 0.88

    # Keyframes / mapping
    keyframe_min_frame_gap: int = 3
    keyframe_translation_ratio: float = 0.08  # * median depth of local points
    keyframe_rotation_deg: float = 8.0
    keyframe_max_frame_gap: int = 45
    triangulate_min_parallax_deg: float = 1.2
    triangulate_max_reproj_px: float = 2.5
    max_track_resets: int = 1

    # Local BA
    local_ba_enabled: bool = True
    local_ba_window: int = 8
    local_ba_interval: int = 2
    local_ba_max_iters: int = 30
    local_ba_f_scale: float = 2.0
    local_ba_min_observations: int = 12

    # Relocalization
    reloc_min_matches: int = 12
    reloc_min_inliers: int = 10
    reloc_max_keyframes: int = 40

    # Loop closure
    loop_enabled: bool = True
    loop_min_keyframe_gap: int = 12
    loop_max_candidates: int = 5
    loop_match_ratio: float = 0.75
    loop_min_matches: int = 12
    loop_min_3d_pairs: int = 10
    loop_min_inliers: int = 10
    loop_inlier_threshold_scale: float = 0.08
    loop_ransac_iters: int = 300
    loop_min_score: float = 2.0
    loop_scale_min: float = 0.2
    loop_scale_max: float = 5.0
    orb_features: int = 600

    # Output
    write_annotated_video: bool = True
    annotated_fps: float = 0.0  # 0 => use source average fps (fallback 30)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SlamConfig:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})
