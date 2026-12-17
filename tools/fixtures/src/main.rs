use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use sha2::{Digest, Sha256};

const ADDRESS: &str = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/validation/0000.parquet";
const DIGEST: &str = "c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770";
const IDENTIFIERS: [&str; 7] = [
    "2277-149896-0000",
    "2277-149896-0002",
    "2035-147960-0000",
    "2035-147960-0001",
    "2086-149214-0001",
    "84-121123-0000",
    "84-121123-0001",
];
/// The clips `conversation.wav` joins, Alice then Bob.
const CONVERSATION: [&str; 2] = ["2277-149896-0002", "2035-147960-0001"];

fn verify_digest(mut source: impl Read, expected: &str) -> anyhow::Result<()> {
    let mut digest = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = source.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    ensure!(
        format!("{:x}", digest.finalize()) == expected,
        "Unexpected LibriSpeech digest"
    );
    Ok(())
}

fn decode_audio(bytes: &[u8]) -> anyhow::Result<Vec<i16>> {
    let mut reader = claxon::FlacReader::new(Cursor::new(bytes))?;
    let information = reader.streaminfo();
    ensure!(
        information.sample_rate == 16000
            && information.channels == 1
            && information.bits_per_sample == 16,
        "Expected mono 16-bit audio at 16000 Hz"
    );
    let samples = reader
        .samples()
        .map(|sample| Ok(i16::try_from(sample?)?))
        .collect::<anyhow::Result<Vec<_>>>()?;
    if let Some(expected) = information.samples {
        ensure!(
            u64::try_from(samples.len())? == expected,
            "Truncated FLAC samples"
        );
    }
    Ok(samples)
}

/// Joins two speakers' clips around half a second of silence.
fn conversation(first: &[i16], second: &[i16]) -> Vec<i16> {
    let mut samples = Vec::with_capacity(first.len() + 8000 + second.len());
    samples.extend_from_slice(first);
    samples.resize(first.len() + 8000, 0);
    samples.extend_from_slice(second);
    samples
}

/// Writes `samples` under a temporary name, then renames them into `destination`.
fn write_clip(destination: &Path, samples: &[i16]) -> anyhow::Result<()> {
    let temporary = destination.with_extension("part");
    write_samples(File::create(&temporary)?, samples)?;
    std::fs::rename(temporary, destination)?;
    Ok(())
}

fn write_samples(output: impl Write + Seek, samples: &[i16]) -> anyhow::Result<()> {
    let specification = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(output, specification)?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

fn field<'row>(row: &'row Row, name: &str) -> anyhow::Result<&'row Field> {
    row.get_column_iter()
        .find_map(|(column, value)| (column == name).then_some(value))
        .with_context(|| format!("Missing Parquet field {name}"))
}

fn extract(source: File, folder: &Path) -> anyhow::Result<()> {
    let reader = SerializedFileReader::new(source)?;
    let mut wanted = IDENTIFIERS.to_vec();
    let mut speakers: [Vec<i16>; 2] = Default::default();
    for row in reader.get_row_iter(None)? {
        let row = row?;
        let Field::Str(identifier) = field(&row, "id")? else {
            anyhow::bail!("Expected a string clip identifier");
        };
        let Some(position) = wanted.iter().position(|wanted| wanted == identifier) else {
            continue;
        };
        let Field::Group(audio) = field(&row, "audio")? else {
            anyhow::bail!("Expected an audio group for {identifier}");
        };
        let Field::Bytes(bytes) = field(audio, "bytes")? else {
            anyhow::bail!("Expected FLAC bytes for {identifier}");
        };
        let Field::Str(text) = field(&row, "text")? else {
            anyhow::bail!("Expected transcript text for {identifier}");
        };
        let samples =
            decode_audio(bytes.data()).with_context(|| format!("Decoding {identifier}"))?;
        write_clip(&folder.join(format!("{identifier}.wav")), &samples)?;
        println!("{identifier} {text}");
        if let Some(speaker) = CONVERSATION.iter().position(|clip| clip == identifier) {
            speakers[speaker] = samples;
        }
        wanted.swap_remove(position);
        if wanted.is_empty() {
            let [first, second] = &speakers;
            return write_clip(
                &folder.join("conversation.wav"),
                &conversation(first, second),
            );
        }
    }
    anyhow::bail!("Missing clips {wanted:?}")
}

fn write_cohort_clip(
    folder: &Path,
    identifier: &str,
    samples: &[i16],
    selected: &mut BTreeSet<String>,
) -> anyhow::Result<()> {
    if selected.len() == 6 || selected.contains(identifier) || samples.len() < 48000 {
        return Ok(());
    }
    std::fs::create_dir_all(folder)?;
    write_clip(
        &folder.join(format!("{identifier}.wav")),
        &samples[..samples.len().min(128000)],
    )?;
    selected.insert(identifier.to_owned());
    Ok(())
}

fn extract_cohort(source: File, folder: &Path) -> anyhow::Result<()> {
    let reader = SerializedFileReader::new(source)?;
    let mut speakers = BTreeMap::<String, BTreeSet<String>>::new();
    for row in reader.get_row_iter(None)? {
        let row = row?;
        let Field::Str(identifier) = field(&row, "id")? else {
            anyhow::bail!("Expected a string clip identifier");
        };
        let (speaker, _) = identifier
            .split_once('-')
            .context("Missing speaker identifier")?;
        let selected = speakers.entry(speaker.to_owned()).or_default();
        if selected.len() == 6 || selected.contains(identifier) {
            continue;
        }
        let Field::Group(audio) = field(&row, "audio")? else {
            anyhow::bail!("Expected an audio group for {identifier}");
        };
        let Field::Bytes(bytes) = field(audio, "bytes")? else {
            anyhow::bail!("Expected FLAC bytes for {identifier}");
        };
        let samples =
            decode_audio(bytes.data()).with_context(|| format!("Decoding {identifier}"))?;
        write_cohort_clip(&folder.join(speaker), identifier, &samples, selected)?;
    }
    ensure!(speakers.len() == 40, "Expected 40 cohort speakers");
    for (speaker, selected) in speakers {
        ensure!(
            selected.len() == 6,
            "Expected six clips for speaker {speaker}"
        );
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args_os().skip(1);
    let cohort = match arguments.next() {
        None => false,
        Some(argument) if argument == "--cohort" && arguments.next().is_none() => true,
        Some(_) => anyhow::bail!("Usage voice-turns-fixtures [--cohort]"),
    };
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    std::fs::create_dir_all(&folder)?;
    let source = folder.join("clean.parquet");
    if !source.try_exists()? {
        let temporary = source.with_extension("part");
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(120)))
            .build()
            .new_agent();
        let mut response = agent.get(ADDRESS).call()?;
        let mut output = File::create(&temporary)?;
        std::io::copy(&mut response.body_mut().as_reader(), &mut output)?;
        output.flush()?;
        verify_digest(File::open(&temporary)?, DIGEST)?;
        std::fs::rename(temporary, &source)?;
    } else {
        verify_digest(File::open(&source)?, DIGEST)?;
    }
    if cohort {
        extract_cohort(File::open(source)?, &folder.join("cohort"))
    } else {
        extract(File::open(source)?, &folder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversation_puts_half_a_second_of_silence_between_the_speakers() {
        let mut expected = vec![7, -3, 12];
        expected.extend([0; 8000]);
        expected.extend([-9, 4]);
        assert_eq!(conversation(&[7, -3, 12], &[-9, 4]), expected);
    }

    #[test]
    fn cohort_selects_six_distinct_clips_and_bounds_duration() {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap();
        let mut selected = std::collections::BTreeSet::new();
        let samples = vec![123; 16000 * 9];
        write_cohort_clip(folder.path(), "84-1-0000", &samples[..47999], &mut selected).unwrap();
        assert!(selected.is_empty());
        for identifier in [
            "84-1-0000",
            "84-1-0000",
            "84-1-0001",
            "84-1-0002",
            "84-1-0003",
            "84-1-0004",
            "84-1-0005",
            "84-1-0006",
        ] {
            let samples = if identifier == "84-1-0001" {
                &samples[..48000]
            } else {
                &samples
            };
            write_cohort_clip(folder.path(), identifier, samples, &mut selected).unwrap();
        }
        assert_eq!(selected.len(), 6);
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 6);
        assert!(!folder.path().join("84-1-0006.wav").exists());
        for identifier in selected {
            let mut reader =
                hound::WavReader::open(folder.path().join(format!("{identifier}.wav"))).unwrap();
            assert_eq!(reader.spec().sample_rate, 16000);
            assert_eq!(reader.spec().channels, 1);
            assert_eq!(reader.spec().bits_per_sample, 16);
            assert_eq!(reader.spec().sample_format, hound::SampleFormat::Int);
            let expected = if identifier == "84-1-0001" {
                48000
            } else {
                128000
            };
            assert_eq!(reader.duration(), expected);
            assert!(reader.samples::<i16>().all(|sample| sample.unwrap() == 123));
        }
    }

    #[test]
    #[ignore = "Requires generated cohort fixtures"]
    fn generated_cohort_has_forty_speakers_and_six_pcm_clips_each() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cohort");
        let speakers = std::fs::read_dir(folder)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(speakers.len(), 40);
        for speaker in speakers {
            assert!(speaker.file_type().unwrap().is_dir());
            let clips = std::fs::read_dir(speaker.path())
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(clips.len(), 6);
            for clip in clips {
                assert_eq!(clip.path().extension().unwrap(), "wav");
                assert!(
                    clip.file_name()
                        .to_str()
                        .unwrap()
                        .starts_with(&format!("{}-", speaker.file_name().to_str().unwrap()))
                );
                let mut reader = hound::WavReader::open(clip.path()).unwrap();
                assert_eq!(reader.spec().sample_rate, 16000);
                assert_eq!(reader.spec().channels, 1);
                assert_eq!(reader.spec().bits_per_sample, 16);
                assert_eq!(reader.spec().sample_format, hound::SampleFormat::Int);
                assert!((48000..=128000).contains(&reader.duration()));
                let duration = usize::try_from(reader.duration()).unwrap();
                assert_eq!(
                    reader
                        .samples::<i16>()
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap()
                        .len(),
                    duration
                );
            }
        }
    }

    #[test]
    fn digest_rejects_corruption() {
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(verify_digest(Cursor::new(b"abc"), expected).is_ok());
        assert!(verify_digest(Cursor::new(b"abd"), expected).is_err());
        assert!(verify_digest(Cursor::new(b""), expected).is_err());
    }

    #[test]
    fn corrupt_audio_is_rejected() {
        for bytes in [b"".as_slice(), b"not FLAC", b"fLaC\x80\x00\x00\x22"] {
            assert!(decode_audio(bytes).is_err());
        }
    }

    fn stream_header(sample_rate: u32, channels: u8, bits_per_sample: u8, samples: u64) -> Vec<u8> {
        let mut bytes = b"fLaC\x80\x00\x00\x22".to_vec();
        bytes.extend_from_slice(&[0, 16, 0, 16, 0, 0, 0, 0, 0, 0]);
        let information = (u64::from(sample_rate) << 44)
            | (u64::from(channels - 1) << 41)
            | (u64::from(bits_per_sample - 1) << 36)
            | samples;
        bytes.extend_from_slice(&information.to_be_bytes());
        bytes.extend_from_slice(&[0; 16]);
        bytes
    }

    #[test]
    fn unsupported_audio_formats_are_rejected() {
        for (rate, channels, precision) in [(8000, 1, 16), (16000, 2, 16), (16000, 1, 24)] {
            let error = decode_audio(&stream_header(rate, channels, precision, 0)).unwrap_err();
            assert_eq!(error.to_string(), "Expected mono 16-bit audio at 16000 Hz");
        }
    }

    #[test]
    fn declared_samples_cannot_be_missing() {
        let error = decode_audio(&stream_header(16000, 1, 16, 16)).unwrap_err();
        assert_eq!(error.to_string(), "Truncated FLAC samples");
    }

    #[test]
    fn corrupt_parquet_is_rejected_without_writing_clips() {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap();
        let mut source = tempfile::tempfile_in(folder.path()).unwrap();
        source.write_all(b"not parquet").unwrap();
        assert!(extract(source, folder.path()).is_err());
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    }

    #[test]
    fn missing_clips_are_reported() {
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;
        use std::sync::Arc;

        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap();
        let mut source = tempfile::tempfile_in(folder.path()).unwrap();
        let schema =
            Arc::new(parse_message_type("message clips { REQUIRED BINARY id (UTF8); }").unwrap());
        SerializedFileWriter::new(&mut source, schema, Default::default())
            .unwrap()
            .close()
            .unwrap();
        let error = extract(source, folder.path()).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("Missing clips {:?}", IDENTIFIERS)
        );
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    }

    #[test]
    fn wav_preserves_signed_sample_boundaries() {
        let samples = [i16::MIN, -32767, -1, 0, 1, 32766, i16::MAX];
        let mut output = Cursor::new(Vec::new());
        write_samples(&mut output, &samples).unwrap();
        output.set_position(0);
        let mut reader = hound::WavReader::new(output).unwrap();
        assert_eq!(reader.spec().sample_rate, 16000);
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(
            reader
                .samples::<i16>()
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
            samples
        );
    }
}
