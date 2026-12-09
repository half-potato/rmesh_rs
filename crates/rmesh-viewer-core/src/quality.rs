//! Shared geometry quality settings for desktop and browser viewers.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortMode {
    /// GPU radix sort, 32-bit depth keys. Default; fastest on Metal/Vulkan
    /// with subgroups (Drs backend).
    Gpu32,
    /// GPU radix sort, 16-bit linearly-quantized depth keys. Half as many
    /// radix passes; quantization can change ordering of nearby intervals.
    Gpu16,
    /// CPU projection cull and `radsort` fallback.
    Cpu,
}

impl std::fmt::Display for SortMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SortMode::Gpu32 => write!(f, "GPU 32-bit"),
            SortMode::Gpu16 => write!(f, "GPU 16-bit"),
            SortMode::Cpu => write!(f, "CPU"),
        }
    }
}

/// Geometry quality presets for the baked-radiance viewer. These control
/// sorting and culling only; screen-space lighting is no longer part of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityPreset {
    /// CPU sort with aggressive importance culling. CPU sorting can be
    /// slower than portable GPU sorting while moving the camera.
    Lowest,
    /// 16-bit GPU sort, no screen-space effects.
    Low,
    Medium,
    /// Full-depth GPU sort with shell and importance culling.
    High,
    /// No shell or importance culling.
    Reference,
}

impl QualityPreset {
    pub const ALL: [QualityPreset; 5] = [
        QualityPreset::Lowest,
        QualityPreset::Low,
        QualityPreset::Medium,
        QualityPreset::High,
        QualityPreset::Reference,
    ];

    pub fn label(self) -> &'static str {
        match self {
            QualityPreset::Lowest => "Lowest",
            QualityPreset::Low => "Low",
            QualityPreset::Medium => "Medium",
            QualityPreset::High => "High",
            QualityPreset::Reference => "Reference",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|p| p.label().eq_ignore_ascii_case(name.trim()))
    }

    /// The knob values this preset stands for:
    /// (sort, shell, importance, importance threshold).
    pub fn knobs(self) -> (SortMode, bool, bool, f32) {
        match self {
            QualityPreset::Lowest => (SortMode::Cpu, true, true, 0.03),
            QualityPreset::Low => (SortMode::Gpu16, true, true, 0.02),
            QualityPreset::Medium => (SortMode::Gpu16, true, true, 0.01),
            QualityPreset::High => (SortMode::Gpu32, true, true, 0.01),
            QualityPreset::Reference => (SortMode::Gpu32, false, false, 0.01),
        }
    }

    /// Continuous quality knob value (`0.0..=1.0`) corresponding to this preset.
    pub fn to_quality_knob(self) -> f32 {
        match self {
            QualityPreset::Lowest => 0.05,
            QualityPreset::Low => 0.28,
            QualityPreset::Medium => 0.55,
            QualityPreset::High => 0.80,
            QualityPreset::Reference => 1.00,
        }
    }
}

/// Map the continuous `Quality` knob (`q in [0.0, 1.0]`, where `1.0` = full
/// lossless base mesh `D_0` and `0.0` = maximum coarsening) to the screen-space
/// angular error threshold `tau` (radians) consumed by `LodCut`.
///
/// Smooth exponential ramp so equal knob increments produce balanced reductions
/// in active Delaunay tetrahedra across the full slider range.
pub fn lod_tau_for_quality(quality: f32) -> f32 {
    let q = quality.clamp(0.0, 1.0);
    if q >= 0.999 {
        return 0.0;
    }
    let t = 1.0 - q;
    // q=1.00 -> 0.0000
    // q=0.80 -> 0.0012 rad (~1 px)
    // q=0.60 -> 0.0049 rad
    // q=0.40 -> 0.0156 rad
    // q=0.20 -> 0.0470 rad
    // q=0.00 -> 0.1390 rad (full multi-level coarsening)
    0.0007 * ((5.3 * t).exp() - 1.0)
}

/// Recommended sort precision for a continuous quality knob value.
/// Always preserves exact 32-bit power-distance sorting so the Empty Circumsphere
/// Theorem guarantees zero depth-order artifacts across the entire `[0.0, 1.0]` range.
pub fn sort_mode_for_quality(_quality: f32) -> SortMode {
    SortMode::Gpu32
}

/// Parse optional `RMESH_QUALITY_KNOB` environment override (`0.0..=1.0`).
pub fn quality_knob_from_env() -> Option<f32> {
    std::env::var("RMESH_QUALITY_KNOB")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
}

