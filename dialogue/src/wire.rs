use serde::{Deserialize, Deserializer, Serialize, Serializer};
/// Адаптивна серіалізація u128: hex-рядок для JSON, 16 байтів для CBOR
mod hash_codec {
    use super::*;
      pub fn serialize<S: Serializer>(val: &u128, s: S) -> Result<S::Ok, S::Error> {
          if s.is_human_readable() {
              s.serialize_str(&format!("{:032x}", val))
          } else {
              s.serialize_bytes(&val.to_le_bytes())
          }
      }
      pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u128, D::Error> {
          if d.is_human_readable() {
              let s = String::deserialize(d)?;
              u128::from_str_radix(&s, 16).map_err(serde::de::Error::custom)
          } else {
              let bytes: Vec<u8> = Deserialize::deserialize(d)?;
              let arr: [u8; 16] = bytes
                   .try_into()
                   .map_err(|_| serde::de::Error::custom("expected 16 bytes"))?;
              Ok(u128::from_le_bytes(arr))
          }
      }
}
/// Компактна схема PhaseInvariant (короткі ключі для мінімального payload)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseInvariant {
    #[serde(rename = "r")]
    pub q_r: u32,
    #[serde(rename = "p")]
    pub q_psi: i32,
    #[serde(rename = "t")]
    pub q_tau: u32,
    #[serde(rename = "d")]
    pub q_df: u32,
    #[serde(rename = "i")]
    pub q_surprisal: u32,
}
/// Компактна схема TransitionWarrant
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionWarrant {
    #[serde(rename = "s")]
    pub seq: u64,
    #[serde(rename = "f")]
    pub from_level: usize,
    #[serde(rename = "l")]
    pub to_level: usize,
    #[serde(rename = "inv")]
    pub invariant: PhaseInvariant,
    #[serde(rename = "ph", with = "hash_codec")]
    pub prev_hash: u128,
    #[serde(rename = "h", with = "hash_codec")]
    pub hash: u128,
}
