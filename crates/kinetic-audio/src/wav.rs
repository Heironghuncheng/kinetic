//! WAV files to mono samples at the rate an encoder takes.

use crate::Error;

/// PCM samples of one channel in `[-1, 1]`.
pub struct Samples {
    pub data: Vec<f32>,
    pub rate: u32,
}

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xfffe;

/// Decodes a RIFF WAVE file of integer (8, 16, 24 or 32 bits) or float (32
/// or 64 bits) samples, averaging its channels.
pub fn decode(bytes: &[u8]) -> Result<Samples, Error> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error("not a WAV file".into()));
    }
    let mut format = None;
    let mut rest = &bytes[12..];
    while rest.len() >= 8 {
        let len = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        let body = &rest[8..(8 + len).min(rest.len())];
        match &rest[..4] {
            b"fmt " => format = Some(Format::parse(body)?),
            b"data" => {
                let f = format.ok_or_else(|| Error("WAV data before its format".into()))?;
                return Ok(Samples {
                    data: f.mono(body),
                    rate: f.rate,
                });
            }
            _ => {}
        }
        rest = &rest[(8 + len + len % 2).min(rest.len())..];
    }
    Err(Error("WAV file without data".into()))
}

#[derive(Clone, Copy)]
struct Format {
    float: bool,
    channels: usize,
    rate: u32,
    bits: usize,
}

impl Format {
    fn parse(b: &[u8]) -> Result<Format, Error> {
        if b.len() < 16 {
            return Err(Error("WAV format chunk too short".into()));
        }
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let mut tag = u16_at(0);
        if tag == EXTENSIBLE && b.len() >= 26 {
            tag = u16_at(24);
        }
        let f = Format {
            float: tag == FLOAT,
            channels: u16_at(2) as usize,
            rate: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            bits: u16_at(14) as usize,
        };
        let supported = matches!((tag, f.bits), (PCM, 8 | 16 | 24 | 32) | (FLOAT, 32 | 64));
        if !supported || f.channels == 0 || f.rate == 0 {
            return Err(Error(format!(
                "unsupported WAV encoding (format {tag}, {} bits, {} channels)",
                f.bits, f.channels
            )));
        }
        Ok(f)
    }

    fn sample(&self, s: &[u8]) -> f32 {
        match (self.float, self.bits) {
            (true, 32) => f32::from_le_bytes(s.try_into().unwrap()),
            (true, _) => f64::from_le_bytes(s.try_into().unwrap()) as f32,
            (false, 8) => (s[0] as f32 - 128.0) / 128.0,
            (false, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
            (false, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
            (false, _) => i32::from_le_bytes(s.try_into().unwrap()) as f32 / 2_147_483_648.0,
        }
    }

    fn mono(&self, data: &[u8]) -> Vec<f32> {
        let width = self.bits / 8;
        data.chunks_exact(width * self.channels)
            .map(|frame| {
                let sum: f32 = frame.chunks_exact(width).map(|s| self.sample(s)).sum();
                sum / self.channels as f32
            })
            .collect()
    }
}

/// `samples` at `rate` per second, by linear interpolation.
pub fn resample(samples: &Samples, rate: u32) -> Vec<f32> {
    if samples.rate == rate || samples.data.is_empty() {
        return samples.data.clone();
    }
    let step = samples.rate as f64 / rate as f64;
    let n = (samples.data.len() as f64 / step).floor() as usize;
    let last = samples.data.len() - 1;
    (0..n)
        .map(|i| {
            let at = i as f64 * step;
            let (j, frac) = (at as usize, (at.fract()) as f32);
            let (a, b) = (samples.data[j.min(last)], samples.data[(j + 1).min(last)]);
            a + (b - a) * frac
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
        out.extend(b"fmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(format.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        let align = channels * bits / 8;
        out.extend((rate * align as u32).to_le_bytes());
        out.extend(align.to_le_bytes());
        out.extend(bits.to_le_bytes());
        out.extend(b"LIST");
        out.extend(3u32.to_le_bytes());
        out.extend(b"abc\0");
        out.extend(b"data");
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }

    #[test]
    fn reads_sixteen_bit_stereo_as_mono() {
        let frames: Vec<u8> = [16384i16, -16384, 32767, 32767]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let s = decode(&wav(PCM, 2, 22050, 16, &frames)).unwrap();
        assert_eq!(s.rate, 22050);
        assert_eq!(s.data, [0.0, 32767.0 / 32768.0]);
    }

    #[test]
    fn reads_float_and_twenty_four_bit() {
        let floats: Vec<u8> = [0.25f32, -1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(
            decode(&wav(FLOAT, 1, 16000, 32, &floats)).unwrap().data,
            [0.25, -1.0]
        );
        let s24 = [0x00, 0x00, 0x80, 0xff, 0xff, 0x7f];
        let s = decode(&wav(PCM, 1, 16000, 24, &s24)).unwrap();
        assert_eq!(s.data, [-1.0, 8_388_607.0 / 8_388_608.0]);
    }

    #[test]
    fn rejects_what_it_cannot_read() {
        assert!(decode(b"OggS").is_err());
        assert!(decode(&wav(2, 1, 16000, 4, &[0, 0])).is_err());
    }

    #[test]
    fn resampling_halves_and_interpolates() {
        let s = Samples {
            data: (0..8).map(|v| v as f32).collect(),
            rate: 32000,
        };
        assert_eq!(resample(&s, 16000), [0.0, 2.0, 4.0, 6.0]);
        let up = resample(
            &Samples {
                data: vec![0.0, 1.0],
                rate: 8000,
            },
            16000,
        );
        assert_eq!(up, [0.0, 0.5, 1.0, 1.0]);
    }
}
