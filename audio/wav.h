#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace harmony::audio {

/*
 * @brief the bytes of a mono, 16-bit PCM WAV file holding these samples.
 * A sample of 1 becomes 32767; anything outside -1..1 is clipped.
 */
inline std::vector<uint8_t> wav_bytes(
    std::span<float const> samples,
    uint32_t sample_rate) {
  uint32_t const data_size = static_cast<uint32_t>(samples.size() * 2);
  std::vector<uint8_t> bytes;
  bytes.reserve(44 + data_size);

  auto const text = [&](char const* four) {
    bytes.insert(bytes.end(), four, four + 4);
  };
  auto const u16 = [&](uint32_t value) {
    bytes.push_back(static_cast<uint8_t>(value & 0xff));
    bytes.push_back(static_cast<uint8_t>(value >> 8 & 0xff));
  };
  auto const u32 = [&](uint32_t value) {
    u16(value & 0xffff);
    u16(value >> 16);
  };

  text("RIFF");
  u32(36 + data_size);
  text("WAVE");

  text("fmt ");
  u32(16); // size of this chunk
  u16(1); // PCM
  u16(1); // channels
  u32(sample_rate);
  u32(sample_rate * 2); // bytes per second
  u16(2); // bytes per sample frame
  u16(16); // bits per sample

  text("data");
  u32(data_size);
  for (float const sample : samples) {
    double const clipped = std::clamp(static_cast<double>(sample), -1.0, 1.0);
    u16(static_cast<uint16_t>(
        static_cast<int16_t>(std::lround(clipped * 32767.0))));
  }

  return bytes;
}

/*
 * @brief writes the samples to a mono, 16-bit PCM WAV file.
 *
 * @returns false if the file could not be written
 */
inline bool write_wav(
    char const* path,
    std::span<float const> samples,
    uint32_t sample_rate) {
  std::FILE* const file = std::fopen(path, "wb");
  if (file == nullptr) {
    return false;
  }

  std::vector<uint8_t> const bytes = wav_bytes(samples, sample_rate);
  bool const written =
      std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();

  return std::fclose(file) == 0 && written;
}

} // namespace harmony::audio
