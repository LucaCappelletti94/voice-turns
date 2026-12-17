use crate::{Backend, Encoder, Error, Phonon, SAMPLE_RATE};

const SOFTWARE: [&str; 8] = [
    "swiftshader",
    "llvmpipe",
    "softpipe",
    "lavapipe",
    "software",
    "basic render",
    "warp",
    "mesa offscreen",
];
/// No CPU we run on beats a GPU encoder this many times faster than realtime.
#[cfg(feature = "gpu")]
const CLEAR_WIN: f64 = 30.0;
/// Below this speed WebGPU may lose to WebGL on the same GPU.
#[cfg(all(feature = "webgl", target_arch = "wasm32"))]
const SLOW_GPU: f64 = 10.0;
/// A GPU at least this fraction of the CPU's speed wins, leaving the CPU to the decoder and the speaker models.
const GPU_SHARE: f64 = 0.85;

/// Accelerator checks and a clock from the platform the encoder runs on.
pub trait Platform {
    /// Whether a GPU adapter exists that is neither a fallback nor a software renderer.
    fn hardware_gpu(&self) -> impl Future<Output = bool>;
    /// Whether WebGL2 runs on a hardware renderer.
    fn hardware_webgl(&self) -> bool;
    /// Milliseconds on a monotonic clock.
    fn now(&self) -> f64;
}

/// Whether an adapter or renderer name belongs to a software renderer.
pub fn software_renderer(name: &str) -> bool {
    let name = name.to_lowercase();
    SOFTWARE.iter().any(|software| name.contains(software))
}

/// A process outside the browser, probing wgpu's native adapter.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub struct Native(std::time::Instant);

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
impl Default for Native {
    fn default() -> Self {
        Self(std::time::Instant::now())
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
impl Platform for Native {
    async fn hardware_gpu(&self) -> bool {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
        else {
            return false;
        };
        let info = adapter.get_info();
        info.device_type != wgpu::DeviceType::Cpu && !software_renderer(&info.name)
    }

    fn hardware_webgl(&self) -> bool {
        false
    }

    fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1000.0
    }
}

async fn create(model: &Phonon, backend: Backend) -> Result<Encoder, Error> {
    match backend {
        Backend::Cpu => Ok(Encoder::cpu()),
        #[cfg(feature = "gpu")]
        Backend::Gpu => Encoder::gpu(model).await,
        #[cfg(not(feature = "gpu"))]
        Backend::Gpu => Err(Error::Encoder("The GPU encoder is not built in".into())),
        #[cfg(all(feature = "webgl", target_arch = "wasm32"))]
        Backend::WebGl => Encoder::webgl(model),
        #[cfg(not(all(feature = "webgl", target_arch = "wasm32")))]
        Backend::WebGl => Err(Error::Encoder("WebGL2 runs only in a browser build".into())),
    }
}

impl Phonon {
    /// Times the second of two probes, after the first builds the encoder's buffers.
    /// Returns the encoder's speed in multiples of realtime.
    async fn speed(&self, encoder: &mut Encoder, platform: &impl Platform) -> Option<f64> {
        self.probe(encoder).await.ok()?;
        let start = platform.now();
        self.probe(encoder).await.ok()?;
        let seconds = (platform.now() - start).max(1.0) / 1000.0;
        Some(Self::PROBE as f64 / SAMPLE_RATE as f64 / seconds)
    }

    /// Starts the remembered encoder, or picks the fastest hardware encoder by probing.
    pub async fn choose(&self, remembered: Option<Backend>, platform: &impl Platform) -> Encoder {
        if let Some(backend) = remembered
            && let Ok(encoder) = create(self, backend).await
        {
            return encoder;
        }
        let mut fastest: Option<(Encoder, f64)> = None;
        #[cfg(feature = "gpu")]
        if platform.hardware_gpu().await
            && let Ok(mut gpu) = Encoder::gpu(self).await
            && let Some(speed) = self.speed(&mut gpu, platform).await
        {
            if speed >= CLEAR_WIN {
                return gpu;
            }
            fastest = Some((gpu, speed));
        }
        #[cfg(all(feature = "webgl", target_arch = "wasm32"))]
        if fastest.as_ref().is_none_or(|(_, best)| *best < SLOW_GPU)
            && platform.hardware_webgl()
            && let Ok(mut webgl) = Encoder::webgl(self)
            && let Some(speed) = self.speed(&mut webgl, platform).await
            && fastest.as_ref().is_none_or(|(_, best)| speed > *best)
        {
            fastest = Some((webgl, speed));
        }
        let Some((accelerated, accelerated_speed)) = fastest else {
            return Encoder::cpu();
        };
        let mut cpu = Encoder::cpu();
        match self.speed(&mut cpu, platform).await {
            Some(cpu_speed) if accelerated_speed < cpu_speed * GPU_SHARE => cpu,
            _ => accelerated,
        }
    }
}
