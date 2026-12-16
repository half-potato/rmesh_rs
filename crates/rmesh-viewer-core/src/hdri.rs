//! Zero-MRT HDRI environment map loading, procedural presets, and GPU GGX/irradiance prefiltering.
//!
//! Uses sdir/rmesh's Z-up convention where `(0, 0, -1)` is sky zenith (row 0 of standard
//! equirectangular `.hdr` files). Pure Rust RGBE decoding keeps desktop and WebAssembly parity.

use half::f16;
use wgpu::util::DeviceExt;

pub const HDRI_SIZE: u32 = 256;
pub const HDRI_LEVELS: u32 = 8; // 256..2
pub const IRRADIANCE_SIZE: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdriPreset {
    Off,
    Studio,
    Overcast,
    Sunset,
    Custom,
}

impl HdriPreset {
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Studio => "studio",
            Self::Overcast => "overcast",
            Self::Sunset => "sunset",
            Self::Custom => "custom",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Studio => "Studio Softbox",
            Self::Overcast => "Overcast Courtyard",
            Self::Sunset => "Golden Sunset",
            Self::Custom => "Custom .hdr",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "studio" | "softbox" => Some(Self::Studio),
            "overcast" | "courtyard" | "outdoor" => Some(Self::Overcast),
            "sunset" | "golden" | "sun" => Some(Self::Sunset),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdriSettings {
    pub preset: HdriPreset,
    pub intensity: f32,
    pub yaw_deg: f32,
    pub show_skybox: bool,
    pub diffuse_scale: f32,
    pub specular_scale: f32,
    pub ao_strength: f32,
}

impl Default for HdriSettings {
    fn default() -> Self {
        Self {
            preset: HdriPreset::Off,
            intensity: 0.0,
            yaw_deg: 0.0,
            show_skybox: true,
            diffuse_scale: 1.0,
            specular_scale: 1.0,
            ao_strength: 1.0,
        }
    }
}

impl HdriSettings {
    /// Golden Sunset environment preset enabled at unit intensity with skybox visible.
    pub fn sunset() -> Self {
        Self {
            preset: HdriPreset::Sunset,
            intensity: 1.0,
            ..Self::default()
        }
    }

    pub fn active_intensity(&self) -> f32 {
        if self.preset == HdriPreset::Off {
            0.0
        } else {
            self.intensity.max(0.0)
        }
    }

    pub fn to_uniform(&self) -> EnvUniform {
        let yaw = self.yaw_deg.to_radians();
        let inten = self.active_intensity();
        EnvUniform {
            params0: [inten, yaw.cos(), yaw.sin(), (HDRI_LEVELS - 1) as f32],
            params1: [
                self.diffuse_scale.max(0.0),
                self.specular_scale.max(0.0),
                self.ao_strength.clamp(0.0, 1.0),
                if self.show_skybox && inten > 0.0 { 1.0 } else { 0.0 },
            ],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EnvUniform {
    /// `[intensity, cos_yaw, sin_yaw, max_mip]`
    pub params0: [f32; 4],
    /// `[diffuse_scale, specular_scale, ao_strength, show_skybox]`
    pub params1: [f32; 4],
}

/// Decode a Radiance `.hdr` (RGBE / RLE) image into linear RGB float32 `(width, height, rgb)`.
pub fn decode_rgbe_hdr(bytes: &[u8]) -> Result<(u32, u32, Vec<f32>), String> {
    let mut pos = 0usize;
    let len = bytes.len();
    let read_line = |p: &mut usize| -> Option<&[u8]> {
        if *p >= len {
            return None;
        }
        let start = *p;
        while *p < len && bytes[*p] != b'\n' {
            *p += 1;
        }
        let end = *p;
        if *p < len && bytes[*p] == b'\n' {
            *p += 1;
        }
        let trimmed = if end > start && bytes[end - 1] == b'\r' {
            &bytes[start..end - 1]
        } else {
            &bytes[start..end]
        };
        Some(trimmed)
    };

    let magic = read_line(&mut pos).ok_or("empty HDR file")?;
    if !magic.starts_with(b"#?RADIANCE") && !magic.starts_with(b"#?RGBE") {
        return Err("missing #?RADIANCE or #?RGBE header".into());
    }
    let mut exposure = 1.0f32;
    loop {
        let line = read_line(&mut pos).ok_or("unexpected EOF in HDR header")?;
        if line.is_empty() {
            break;
        }
        if let Ok(s) = std::str::from_utf8(line) {
            if let Some(rest) = s.strip_prefix("EXPOSURE=") {
                if let Ok(v) = rest.trim().parse::<f32>() {
                    if v.is_finite() && v > 0.0 {
                        exposure *= v;
                    }
                }
            }
        }
    }

    let res_line = read_line(&mut pos).ok_or("missing HDR resolution line")?;
    let res_str = std::str::from_utf8(res_line).map_err(|_| "invalid UTF-8 in resolution line")?;
    let toks: Vec<&str> = res_str.split_whitespace().collect();
    if toks.len() != 4 {
        return Err(format!("unexpected HDR resolution line: {res_str}"));
    }
    let flip_y = match toks[0] {
        "-Y" => false,
        "+Y" => true,
        other => return Err(format!("unsupported HDR Y orientation: {other}")),
    };
    let height: usize = toks[1].parse().map_err(|_| "invalid HDR height")?;
    let flip_x = match toks[2] {
        "+X" => false,
        "-X" => true,
        other => return Err(format!("unsupported HDR X orientation: {other}")),
    };
    let width: usize = toks[3].parse().map_err(|_| "invalid HDR width")?;
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(format!("unsupported HDR dimensions {width}x{height}"));
    }

    let mut out = vec![0.0f32; width * height * 3];
    let mut scanline = vec![0u8; width * 4];
    let inv_exposure = 1.0 / exposure;

    for y in 0..height {
        if pos + 4 > len {
            return Err("unexpected EOF in HDR scanline".into());
        }
        let b0 = bytes[pos];
        let b1 = bytes[pos + 1];
        let b2 = bytes[pos + 2];
        let b3 = bytes[pos + 3];
        let is_new_rle = width >= 8
            && width <= 32767
            && b0 == 2
            && b1 == 2
            && ((b2 as usize) << 8 | (b3 as usize)) == width;
        if is_new_rle {
            pos += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < width {
                    if pos >= len {
                        return Err("unexpected EOF in HDR RLE run".into());
                    }
                    let code = bytes[pos] as usize;
                    pos += 1;
                    if code > 128 {
                        let count = code - 128;
                        if pos >= len || x + count > width {
                            return Err("corrupt HDR RLE repeat run".into());
                        }
                        let val = bytes[pos];
                        pos += 1;
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = val;
                        }
                        x += count;
                    } else {
                        let count = code;
                        if count == 0 || pos + count > len || x + count > width {
                            return Err("corrupt HDR RLE literal run".into());
                        }
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = bytes[pos + k];
                        }
                        pos += count;
                        x += count;
                    }
                }
            }
        } else {
            // Raw or old-style RLE RGBE scanline
            let mut x = 0usize;
            let mut rshift = 0u32;
            while x < width {
                if pos + 4 > len {
                    return Err("unexpected EOF in raw HDR scanline".into());
                }
                let r = bytes[pos];
                let g = bytes[pos + 1];
                let b = bytes[pos + 2];
                let e = bytes[pos + 3];
                pos += 4;
                if r == 1 && g == 1 && b == 1 {
                    let count = (e as usize) << rshift;
                    if x == 0 || x + count > width {
                        return Err("corrupt old-RLE HDR run".into());
                    }
                    let prev = [
                        scanline[(x - 1) * 4],
                        scanline[(x - 1) * 4 + 1],
                        scanline[(x - 1) * 4 + 2],
                        scanline[(x - 1) * 4 + 3],
                    ];
                    for k in 0..count {
                        scanline[(x + k) * 4..((x + k) * 4 + 4)].copy_from_slice(&prev);
                    }
                    x += count;
                    rshift += 8;
                } else {
                    scanline[x * 4] = r;
                    scanline[x * 4 + 1] = g;
                    scanline[x * 4 + 2] = b;
                    scanline[x * 4 + 3] = e;
                    x += 1;
                    rshift = 0;
                }
            }
        }

        let dst_y = if flip_y { height - 1 - y } else { y };
        for x in 0..width {
            let dst_x = if flip_x { width - 1 - x } else { x };
            let e = scanline[x * 4 + 3];
            let base = (dst_y * width + dst_x) * 3;
            if e == 0 {
                out[base] = 0.0;
                out[base + 1] = 0.0;
                out[base + 2] = 0.0;
            } else {
                let scale = 2.0f32.powi((e as i32) - 128 - 8) * inv_exposure;
                out[base] = (scanline[x * 4] as f32 + 0.5) * scale;
                out[base + 1] = (scanline[x * 4 + 1] as f32 + 0.5) * scale;
                out[base + 2] = (scanline[x * 4 + 2] as f32 + 0.5) * scale;
            }
        }
    }

    Ok((width as u32, height as u32, out))
}

/// Generate a built-in linear HDR equirectangular image (`w * h * 3` floats, row 0 = sky zenith `-Z`).
pub fn generate_preset_equirect(preset: HdriPreset, w: u32, h: u32) -> Vec<f32> {
    let mut rgb = vec![0.0f32; (w * h * 3) as usize];
    if preset == HdriPreset::Off {
        return rgb;
    }
    let pi = std::f32::consts::PI;
    let two_pi = 2.0 * pi;
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let theta = v * pi; // 0 = zenith (-Z), pi = nadir (+Z)
        let st = theta.sin();
        let ct = theta.cos(); // +1 = up (-Z), -1 = down (+Z)
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let phi = u * two_pi;
            let dir = glam::Vec3::new(st * phi.cos(), st * phi.sin(), -ct);
            let up = -dir.z; // +1 at zenith, -1 at nadir
            let c = match preset {
                HdriPreset::Studio => {
                    // Dark matte studio enclosure + 3 crisp HDR softbox area panels
                    let mut col = glam::Vec3::splat(0.06) + glam::Vec3::new(0.04, 0.045, 0.055) * up.max(0.0);
                    // Overhead softbox
                    if up > 0.72 && dir.x.abs() < 0.48 && dir.y.abs() < 0.30 {
                        col += glam::Vec3::new(7.5, 7.6, 8.0);
                    }
                    // Warm key softbox (azimuth ~ 35 deg, elevation ~ 25 deg)
                    let key_dir = glam::Vec3::new(0.74, 0.52, -0.42).normalize();
                    let kd = dir.dot(key_dir);
                    if kd > 0.90 {
                        let edge = ((kd - 0.90) / 0.03).clamp(0.0, 1.0);
                        col += glam::Vec3::new(14.0, 12.2, 9.8) * edge;
                    }
                    // Cool rim softbox (opposite side)
                    let rim_dir = glam::Vec3::new(-0.80, -0.42, -0.42).normalize();
                    let rd = dir.dot(rim_dir);
                    if rd > 0.93 {
                        let edge = ((rd - 0.93) / 0.025).clamp(0.0, 1.0);
                        col += glam::Vec3::new(6.5, 8.5, 12.0) * edge;
                    }
                    // Subtle warm floor reflection strip
                    if up < -0.05 {
                        col = col * 0.4 + glam::Vec3::new(0.07, 0.065, 0.06);
                    }
                    col
                }
                HdriPreset::Overcast => {
                    // Realistic overcast outdoor sky + dark horizon structures + warm paved ground
                    let horizon_h = 0.14
                        + 0.09 * (phi * 2.0 + 0.5).sin().max(0.0)
                        + 0.06 * (phi * 5.0 - 1.1).cos().max(0.0)
                        + 0.03 * (phi * 13.0).sin().abs();
                    if up > horizon_h {
                        let t = ((up - horizon_h) / (1.0 - horizon_h)).clamp(0.0, 1.0);
                        let cloud = 0.85
                            + 0.15 * (phi * 3.0 + theta * 4.0).sin() * (phi * 7.0 - theta * 2.0).cos();
                        let sky = glam::Vec3::new(1.5, 1.6, 1.75)
                            .lerp(glam::Vec3::new(2.8, 3.1, 3.5), t.powf(0.6))
                            * cloud;
                        sky
                    } else if up > 0.0 {
                        // Tree/building silhouette band for crisp mirror reflections
                        let facade = 0.5 + 0.5 * ((phi * 18.0).sin() * (up * 45.0).sin()).max(0.0);
                        glam::Vec3::new(0.18, 0.16, 0.14) * (0.6 + 0.4 * facade)
                    } else {
                        let g = (-up).clamp(0.0, 1.0);
                        glam::Vec3::new(0.28, 0.27, 0.24).lerp(glam::Vec3::new(0.16, 0.17, 0.14), g)
                    }
                }
                HdriPreset::Sunset => {
                    let sun_dir = glam::Vec3::new(0.88, 0.32, -0.35).normalize();
                    let sd = dir.dot(sun_dir).max(0.0);
                    let mut col = if up >= 0.0 {
                        let t = up.powf(0.55);
                        glam::Vec3::new(2.4, 0.85, 0.35).lerp(glam::Vec3::new(0.18, 0.32, 0.78), t)
                    } else {
                        let g = (-up).clamp(0.0, 1.0);
                        glam::Vec3::new(0.32, 0.20, 0.14).lerp(glam::Vec3::new(0.07, 0.06, 0.08), g)
                    };
                    // Atmospheric glow + sharp HDR sun disc
                    col += glam::Vec3::new(2.2, 1.0, 0.35) * sd.powf(12.0);
                    if sd > 0.9965 {
                        let disc = ((sd - 0.9965) / 0.002).clamp(0.0, 1.0);
                        col += glam::Vec3::new(45.0, 32.0, 18.0) * disc;
                    }
                    col
                }
                HdriPreset::Off | HdriPreset::Custom => glam::Vec3::ZERO,
            };
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = c.x.max(0.0);
            rgb[idx + 1] = c.y.max(0.0);
            rgb[idx + 2] = c.z.max(0.0);
        }
    }
    rgb
}

pub struct HdriEnvironment {
    pub env_tex: wgpu::Texture,
    pub env_cube_view: wgpu::TextureView,
    pub irradiance_tex: wgpu::Texture,
    pub irradiance_cube_view: wgpu::TextureView,
    pub env_sampler: wgpu::Sampler,
    pub uniform_buf: wgpu::Buffer,
    equirect_pipeline: wgpu::ComputePipeline,
    downsample_pipeline: wgpu::ComputePipeline,
    ggx_pipeline: wgpu::ComputePipeline,
    irradiance_pipeline: wgpu::ComputePipeline,
    equirect_sampler: wgpu::Sampler,
    pub settings: HdriSettings,
    pub revision: u64,
}

impl HdriEnvironment {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let env_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdri prefiltered specular cubemap"),
            size: wgpu::Extent3d {
                width: HDRI_SIZE,
                height: HDRI_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: HDRI_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let env_cube_view = env_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let irradiance_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdri diffuse irradiance cubemap"),
            size: wgpu::Extent3d {
                width: IRRADIANCE_SIZE,
                height: IRRADIANCE_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let irradiance_cube_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdri cubemap sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let equirect_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdri equirect sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let settings = HdriSettings::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hdri env uniform"),
            contents: bytemuck::bytes_of(&settings.to_uniform()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shader_src = format!(
            "{}\n{}",
            include_str!("wgsl/probe_cube.wgsl"),
            include_str!("wgsl/hdri_prefilter.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hdri_prefilter.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });
        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let equirect_pipeline = make_pipe("equirect_to_cube");
        let downsample_pipeline = make_pipe("downsample_cube");
        let ggx_pipeline = make_pipe("prefilter_ggx");
        let irradiance_pipeline = make_pipe("prefilter_irradiance");

        let mut env = Self {
            env_tex,
            env_cube_view,
            irradiance_tex,
            irradiance_cube_view,
            env_sampler,
            uniform_buf,
            equirect_pipeline,
            downsample_pipeline,
            ggx_pipeline,
            irradiance_pipeline,
            equirect_sampler,
            settings,
            revision: 0,
        };
        // Initialize cubemaps cleanly to zero so uninitialized texture reads cannot occur.
        env.upload_equirect(device, queue, 4, 2, &vec![0.0f32; 4 * 2 * 3]);
        // Apply optional RMESH_HDRI* environment overrides for headless captures/A-Bs.
        env.apply_env_vars(device, queue);
        env
    }

    pub fn apply_env_vars(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Ok(spec) = std::env::var("RMESH_HDRI") else {
            return;
        };
        let mut s = self.settings;
        if let Some(preset) = HdriPreset::from_name(&spec) {
            s.preset = preset;
            s.intensity = if preset == HdriPreset::Off { 0.0 } else { 1.0 };
        } else {
            // Treat as filesystem path to a .hdr file
            #[cfg(not(target_arch = "wasm32"))]
            {
                match std::fs::read(&spec).map_err(|e| e.to_string()).and_then(|b| decode_rgbe_hdr(&b)) {
                    Ok((w, h, rgb)) => {
                        log::info!("Loaded RMESH_HDRI {spec} ({w}x{h})");
                        s.preset = HdriPreset::Custom;
                        s.intensity = 1.0;
                        self.upload_equirect(device, queue, w, h, &rgb);
                    }
                    Err(e) => {
                        log::error!("Failed to load RMESH_HDRI={spec}: {e}");
                        return;
                    }
                }
            }
        }
        if let Ok(v) = std::env::var("RMESH_HDRI_INTENSITY") {
            if let Ok(f) = v.parse::<f32>() {
                if f.is_finite() {
                    s.intensity = f.max(0.0);
                }
            }
        }
        if let Ok(v) = std::env::var("RMESH_HDRI_YAW") {
            if let Ok(f) = v.parse::<f32>() {
                if f.is_finite() {
                    s.yaw_deg = f;
                }
            }
        }
        if let Ok(v) = std::env::var("RMESH_HDRI_SKYBOX") {
            s.show_skybox = !matches!(v.as_str(), "0" | "false" | "off");
        }
        if let Ok(v) = std::env::var("RMESH_HDRI_AO") {
            if let Ok(f) = v.parse::<f32>() {
                if f.is_finite() {
                    s.ao_strength = f.clamp(0.0, 1.0);
                }
            }
        }
        if let Ok(v) = std::env::var("RMESH_HDRI_DIFFUSE") {
            if let Ok(f) = v.parse::<f32>() {
                if f.is_finite() {
                    s.diffuse_scale = f.max(0.0);
                }
            }
        }
        if let Ok(v) = std::env::var("RMESH_HDRI_SPECULAR") {
            if let Ok(f) = v.parse::<f32>() {
                if f.is_finite() {
                    s.specular_scale = f.max(0.0);
                }
            }
        }
        if s.preset != HdriPreset::Custom {
            self.set_preset(device, queue, s.preset);
        }
        self.update_settings(queue, s);
    }

    pub fn set_preset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, preset: HdriPreset) {
        self.settings.preset = preset;
        if preset != HdriPreset::Off && self.settings.intensity <= 0.0 {
            self.settings.intensity = 1.0;
        }
        let (w, h) = (512u32, 256u32);
        let rgb = generate_preset_equirect(preset, w, h);
        self.upload_equirect(device, queue, w, h, &rgb);
        self.update_settings(queue, self.settings);
    }

    pub fn load_hdr_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Result<(u32, u32), String> {
        let (w, h, rgb) = decode_rgbe_hdr(bytes)?;
        self.settings.preset = HdriPreset::Custom;
        if self.settings.intensity <= 0.0 {
            self.settings.intensity = 1.0;
        }
        self.upload_equirect(device, queue, w, h, &rgb);
        self.update_settings(queue, self.settings);
        Ok((w, h))
    }

    pub fn update_settings(&mut self, queue: &wgpu::Queue, settings: HdriSettings) {
        self.settings = settings;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&settings.to_uniform()));
        self.revision = self.revision.wrapping_add(1);
    }

    /// Upload an equirectangular RGB float32 image and GPU-prefilter its cubemap mips + diffuse irradiance.
    pub fn upload_equirect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgb_f32: &[f32],
    ) {
        assert_eq!(rgb_f32.len(), (width * height * 3) as usize);
        let mut rgba16 = Vec::with_capacity((width * height * 4) as usize);
        for c in rgb_f32.chunks_exact(3) {
            rgba16.push(f16::from_f32(c[0].clamp(0.0, 65504.0)).to_bits());
            rgba16.push(f16::from_f32(c[1].clamp(0.0, 65504.0)).to_bits());
            rgba16.push(f16::from_f32(c[2].clamp(0.0, 65504.0)).to_bits());
            rgba16.push(f16::from_f32(1.0).to_bits());
        }
        let equirect_tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("hdri equirect staging"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&rgba16),
        );
        let equirect_view = equirect_tex.create_view(&Default::default());

        let mip_view = |tex: &wgpu::Texture, mip: u32| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        // Build a temporary mipmapped source cubemap so GGX & irradiance prefiltering can
        // use filtered importance sampling (eliminating HDR sun/softbox fireflies).
        let src_cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdri source mip pyramid"),
            size: wgpu::Extent3d {
                width: HDRI_SIZE,
                height: HDRI_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: HDRI_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let src_cube_full = src_cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hdri prefilter"),
        });

        // 1a. Equirectangular -> src_cube mip 0 and env_tex mip 0 (sharp skybox / r=0.04 mirror)
        for out_tex in [&src_cube, &self.env_tex] {
            let cfg = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hdri eq2cube cfg"),
                contents: bytemuck::cast_slice(&[HDRI_SIZE, 0u32, HDRI_LEVELS, 1u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let out0 = mip_view(out_tex, 0);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hdri eq2cube bg"),
                layout: &self.equirect_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&equirect_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.equirect_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&out0) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hdri equirect_to_cube"),
                ..Default::default()
            });
            pass.set_pipeline(&self.equirect_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(HDRI_SIZE.div_ceil(8), HDRI_SIZE.div_ceil(8), 6);
        }

        // 1b. Downsample src_cube mip pyramid (mips 1..HDRI_LEVELS) for filtered importance sampling
        for level in 1..HDRI_LEVELS {
            let size = (HDRI_SIZE >> level).max(1);
            let cfg = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hdri downsample cfg"),
                contents: bytemuck::cast_slice(&[size, level, HDRI_LEVELS, 1u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let src_prev = src_cube.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                base_mip_level: level - 1,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let out_mip = mip_view(&src_cube, level);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hdri downsample bg"),
                layout: &self.downsample_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&out_mip) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&src_prev) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hdri downsample_cube"),
                ..Default::default()
            });
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }

        // 2. GGX specular prefilter mips 1..HDRI_LEVELS (quadratic roughness + filtered importance sampling)
        for level in 1..HDRI_LEVELS {
            let size = (HDRI_SIZE >> level).max(1);
            let samples = if level <= 2 { 256u32 } else { 512u32 };
            let cfg = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hdri ggx cfg"),
                contents: bytemuck::cast_slice(&[size, level, HDRI_LEVELS, samples]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let out_mip = mip_view(&self.env_tex, level);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hdri ggx bg"),
                layout: &self.ggx_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&out_mip) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&src_cube_full) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hdri prefilter_ggx"),
                ..Default::default()
            });
            pass.set_pipeline(&self.ggx_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }

        // 3. Diffuse cosine-weighted irradiance cubemap (32x32x6)
        {
            let cfg = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hdri irradiance cfg"),
                contents: bytemuck::cast_slice(&[IRRADIANCE_SIZE, 0u32, HDRI_LEVELS, 512u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let out_irr = mip_view(&self.irradiance_tex, 0);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hdri irradiance bg"),
                layout: &self.irradiance_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&out_irr) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&src_cube_full) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hdri prefilter_irradiance"),
                ..Default::default()
            });
            pass.set_pipeline(&self.irradiance_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                IRRADIANCE_SIZE.div_ceil(8),
                IRRADIANCE_SIZE.div_ceil(8),
                6,
            );
        }

        queue.submit(std::iter::once(encoder.finish()));
        self.revision = self.revision.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rgbe_uncompressed_and_rle() {
        // 1. Uncompressed 2x1 HDR
        let mut raw = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n".to_vec();
        // Pixel 0: (1.0, 0.5, 0.25) -> exp=129 (scale=2/256): r=128, g=64, b=32, e=129
        raw.extend_from_slice(&[128, 64, 32, 129]);
        // Pixel 1: black
        raw.extend_from_slice(&[0, 0, 0, 0]);
        let (w, h, rgb) = decode_rgbe_hdr(&raw).unwrap();
        assert_eq!((w, h), (2, 1));
        assert!((rgb[0] - 1.004).abs() < 0.01);
        assert!((rgb[1] - 0.504).abs() < 0.01);
        assert!((rgb[2] - 0.254).abs() < 0.01);
        assert_eq!(&rgb[3..6], &[0.0, 0.0, 0.0]);

        // 2. New-style RLE 8x1 HDR (constant bright white)
        let mut rle = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n".to_vec();
        rle.extend_from_slice(&[2, 2, 0, 8]); // new RLE header for width=8
        for &val in &[128u8, 128, 128, 130] {
            rle.push(128 + 8); // repeat 8 times
            rle.push(val);
        }
        let (w2, h2, rgb2) = decode_rgbe_hdr(&rle).unwrap();
        assert_eq!((w2, h2), (8, 1));
        for px in rgb2.chunks_exact(3) {
            assert!((px[0] - 2.008).abs() < 0.02);
            assert!((px[1] - 2.008).abs() < 0.02);
            assert!((px[2] - 2.008).abs() < 0.02);
        }
    }

    #[test]
    fn presets_produce_finite_nonnegative_hdr() {
        for preset in [HdriPreset::Studio, HdriPreset::Overcast, HdriPreset::Sunset] {
            let rgb = generate_preset_equirect(preset, 64, 32);
            assert_eq!(rgb.len(), 64 * 32 * 3);
            assert!(rgb.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(rgb.iter().copied().fold(0.0f32, f32::max) > 1.5);
            assert_eq!(HdriPreset::from_name(preset.name()), Some(preset));
        }
        assert_eq!(HdriPreset::from_name(HdriPreset::Off.name()), Some(HdriPreset::Off));
        let sunset = HdriSettings::sunset();
        assert_eq!(sunset.preset, HdriPreset::Sunset);
        assert_eq!(sunset.active_intensity(), 1.0);
        assert!(sunset.show_skybox);
    }
}
