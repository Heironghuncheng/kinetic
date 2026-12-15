//! Sound in prompts: WAV files encoded to rows that take the place of the
//! audio token the chat template writes.

use kinetic_audio::{AudioEncoder, Embeddings as Sound};
use kinetic_vision::Embeddings;

use crate::backend::PromptImage;
use crate::engine::RequestError;

/// The tokens chat templates write where a sound goes; LFM3-Omni's
/// template writes the markers around it itself.
pub const AUDIO_PLACEHOLDERS: &[&str] = &["<|audio|>"];

pub struct Hearing<'a> {
    pub encoder: AudioEncoder<'a>,
    pub placeholder: u32,
}

impl Hearing<'_> {
    /// Encodes `files` and widens each placeholder token in `ids` to one per
    /// row, moving the images in `media` placed after it along and adding
    /// the sounds among them in prompt order.
    ///
    /// A sound runs as one row of an image, so it takes consecutive
    /// positions on models without positions over an image's grid.
    pub fn place(
        &self,
        files: &[Vec<u8>],
        ids: &mut Vec<u32>,
        media: &mut Vec<PromptImage>,
    ) -> Result<(), RequestError> {
        let places: Vec<usize> = (0..ids.len())
            .filter(|&i| ids[i] == self.placeholder)
            .collect();
        if places.len() != files.len() || ids.last() == Some(&self.placeholder) {
            return Err(RequestError(format!(
                "the chat template placed {} of {} sounds",
                places.len(),
                files.len()
            )));
        }
        let sounds = files
            .iter()
            .enumerate()
            .map(|(n, bytes)| {
                self.encoder
                    .encode_wav(bytes)
                    .map_err(|e| RequestError(format!("sound {}: {e}", n + 1)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        splice(ids, self.placeholder, &places, sounds, media);
        Ok(())
    }
}

/// Widens the token at each of `places` in `ids` to one per row of its
/// sound, moves the images in `media` after it along, and adds the sounds
/// among them in prompt order.
fn splice(
    ids: &mut Vec<u32>,
    placeholder: u32,
    places: &[usize],
    sounds: Vec<Sound>,
    media: &mut Vec<PromptImage>,
) {
    // each sound's rows stand where its one token stood
    let grown_before = |at: usize| -> usize {
        places
            .iter()
            .zip(&sounds)
            .filter(|(&p, _)| p < at)
            .map(|(_, s)| s.len - 1)
            .sum()
    };
    for image in media.iter_mut() {
        image.at += grown_before(image.at);
    }
    let mut widened = Vec::with_capacity(ids.len());
    let mut next = 0;
    for (&place, sound) in places.iter().zip(sounds) {
        widened.extend_from_slice(&ids[next..place]);
        media.push(PromptImage {
            at: widened.len(),
            image: Embeddings {
                width: sound.len,
                height: 1,
                rows: sound.rows,
            },
        });
        widened.extend(std::iter::repeat_n(placeholder, sound.len));
        next = place + 1;
    }
    widened.extend_from_slice(&ids[next..]);
    *ids = widened;
    media.sort_by_key(|m| m.at);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(m: &PromptImage) -> (usize, usize, f32) {
        (m.at, m.image.width * m.image.height, m.image.rows[0])
    }

    #[test]
    fn sounds_widen_and_push_later_images_along() {
        // text 7, an image of two rows (9 9) at 1, a sound token 5 at 4
        let mut ids = vec![7, 9, 9, 7, 5, 7];
        let mut media = vec![PromptImage {
            at: 1,
            image: Embeddings {
                rows: vec![1.0; 2],
                width: 2,
                height: 1,
            },
        }];
        let sound = |v: f32, len| Sound {
            rows: vec![v; len],
            len,
        };
        splice(&mut ids, 5, &[4], vec![sound(2.0, 3)], &mut media);
        assert_eq!(ids, [7, 9, 9, 7, 5, 5, 5, 7]);
        assert_eq!(
            media.iter().map(rows).collect::<Vec<_>>(),
            [(1, 2, 1.0), (4, 3, 2.0)]
        );

        let mut ids = vec![5, 7, 9, 7];
        let mut media = vec![PromptImage {
            at: 2,
            image: Embeddings {
                rows: vec![1.0],
                width: 1,
                height: 1,
            },
        }];
        splice(&mut ids, 5, &[0], vec![sound(2.0, 2)], &mut media);
        assert_eq!(ids, [5, 5, 7, 9, 7]);
        assert_eq!(
            media.iter().map(rows).collect::<Vec<_>>(),
            [(0, 2, 2.0), (3, 1, 1.0)]
        );
    }
}
