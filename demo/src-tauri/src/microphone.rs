use crate::session::Sink;
use cpal::{
    Device, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

/// The default input device, recording until dropped.
pub struct Microphone(
    #[expect(dead_code, reason = "Dropping the stream closes the device")] Stream,
);

/// Opens the default input device at its default rate and delivers mono audio to `sink`.
pub fn open(sink: Sink) -> Result<(Microphone, usize), String> {
    let device = cpal::default_host()
        .default_input_device()
        .ok_or("No microphone is available")?;
    let supported = device
        .default_input_config()
        .map_err(|error| format!("Cannot use the microphone ({error})"))?;
    let config = supported.config();
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build::<f32>(&device, config, sink),
        SampleFormat::I16 => build::<i16>(&device, config, sink),
        SampleFormat::I32 => build::<i32>(&device, config, sink),
        SampleFormat::U16 => build::<u16>(&device, config, sink),
        format => {
            return Err(format!(
                "The microphone delivers unsupported {format} samples"
            ));
        }
    }
    .map_err(|error| format!("Cannot open the microphone ({error})"))?;
    stream
        .play()
        .map_err(|error| format!("Cannot start the microphone ({error})"))?;
    Ok((Microphone(stream), supported.sample_rate() as usize))
}

fn build<T>(device: &Device, config: StreamConfig, sink: Sink) -> Result<Stream, cpal::Error>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = usize::from(config.channels).max(1);
    let failures = sink.clone();
    device.build_input_stream::<T, _, _>(
        config,
        move |data: &[T], _| {
            let scale = 1.0 / channels as f32;
            sink.push(
                data.chunks_exact(channels)
                    .map(|frame| {
                        frame
                            .iter()
                            .map(|&sample| sample.to_sample::<f32>())
                            .sum::<f32>()
                            * scale
                    })
                    .collect(),
            );
        },
        move |error| {
            if !matches!(
                error.kind(),
                ErrorKind::DeviceBusy
                    | ErrorKind::DeviceChanged
                    | ErrorKind::RealtimeDenied
                    | ErrorKind::Xrun
            ) {
                failures.fail(format!("The microphone stopped ({error})"));
            }
        },
        None,
    )
}
