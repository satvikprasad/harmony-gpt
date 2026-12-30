#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "analysis.h"
#include "corpus.h"
#include "generator.h"
#include "notes.h"
#include "roughness.h"
#include "synth.h"
#include "timbre.h"
#include "wav.h"

using namespace harmony::audio;

namespace {

int failures = 0;

void check(bool ok, char const* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

constexpr int32_t pitches = 24;
constexpr Token B = bar_token;
constexpr Token R = rest_token;
constexpr Token H = hold_token;

constexpr Token p(int32_t pitch) {
  return pitch_token(pitch);
}

bool near(double x, double y, double tolerance = 1e-9) {
  return std::abs(x - y) <= tolerance;
}

// the step with the lowest roughness against pitch 0, searched in [from, to]
int32_t smoothest(PitchTable const& table, int32_t from, int32_t to) {
  int32_t best = from;
  for (int32_t q = from; q <= to; ++q) {
    best = table(0, q) < table(0, best) ? q : best;
  }

  return best;
}

bool is_dip(PitchTable const& table, int32_t q) {
  return table(0, q) < table(0, q - 1) && table(0, q) < table(0, q + 1);
}

static_assert(p(0) == 4 && p(23) == 27);
static_assert(vocabulary_size(pitches) == 28);

} // namespace

int main(int argc, char** argv) {
  // two bars of two steps:
  //   voice 0: pitch 0 held for three steps, then pitch 7
  //   voice 1: rest, pitch 4, hold, rest
  //   voice 2: pitch 9 struck twice, then silence
  std::vector<Token> const tokens{
      bos_token,
      B,
      p(0),
      R,
      p(9),
      H,
      p(4),
      p(9),
      B,
      H,
      H,
      R,
      p(7),
      R,
      R,
  };
  Piece const piece = decode(tokens, pitches);

  std::vector<NoteEvent> const expected{
      {.voice = 0, .pitch = 0, .start = 0, .length = 3},
      {.voice = 2, .pitch = 9, .start = 0, .length = 1},
      {.voice = 1, .pitch = 4, .start = 1, .length = 2},
      {.voice = 2, .pitch = 9, .start = 1, .length = 1},
      {.voice = 0, .pitch = 7, .start = 3, .length = 1},
  };
  check(piece.notes == expected, "a known sequence gives the expected notes");

  std::vector<Step> const expected_steps{
      {0, silent, 9},
      {0, 4, 9},
      {0, 4, silent},
      {7, silent, silent},
  };
  check(
      piece.steps == expected_steps,
      "each step lists the pitch sounding in every voice");
  check(
      piece.bars == std::vector<uint32_t>{0, 2} && piece.malformed == 0,
      "bar lines are recorded at the step they precede");

  Piece const solo = only_voice(piece, 1);
  check(
      solo.notes ==
              std::vector<NoteEvent>{
                  {.voice = 1, .pitch = 4, .start = 1, .length = 2}} &&
          solo.steps ==
              std::vector<Step>{
                  {silent, silent, silent},
                  {silent, 4, silent},
                  {silent, 4, silent},
                  {silent, silent, silent}} &&
          solo.bars == piece.bars,
      "one voice can be taken out of a piece, keeping its length and bars");

  Piece const no_bos = decode(std::vector<Token>{p(1), p(2), p(3)}, pitches);
  check(
      no_bos.notes.size() == 3 && no_bos.steps.size() == 1 &&
          no_bos.malformed == 0,
      "the leading BOS is optional");

  Piece const orphan = decode(std::vector<Token>{H, p(5), R, H, H, H}, pitches);
  check(
      orphan.notes ==
              std::vector<NoteEvent>{
                  {.voice = 1, .pitch = 5, .start = 0, .length = 2}} &&
          orphan.steps ==
              std::vector<Step>{{silent, 5, silent}, {silent, 5, silent}} &&
          orphan.malformed == 0,
      "a hold with no note sounding is a rest");

  Piece const after_rest =
      decode(std::vector<Token>{p(5), R, R, R, R, R, H, R, R}, pitches);
  check(
      after_rest.notes ==
              std::vector<NoteEvent>{
                  {.voice = 0, .pitch = 5, .start = 0, .length = 1}} &&
          after_rest.steps[2] == Step{silent, silent, silent},
      "a rest ends a note, so a later hold does not revive it");

  Piece const rests = decode(
      std::vector<Token>{bos_token, B, R, R, R, R, R, R, B, R, R, R}, pitches);
  check(
      rests.notes.empty() && rests.steps.size() == 3 &&
          rests.steps[1] == Step{silent, silent, silent} &&
          rests.bars == std::vector<uint32_t>{0, 2},
      "an all-rest piece has steps and bars but no notes");

  Piece const empty = decode(std::vector<Token>{}, pitches);
  check(
      empty.notes.empty() && empty.steps.empty() && empty.bars.empty() &&
          empty.malformed == 0,
      "an empty sequence is an empty piece");

  Piece const cut_short = decode(std::vector<Token>{p(1), p(2)}, pitches);
  check(
      cut_short.steps == std::vector<Step>{{1, 2, silent}} &&
          cut_short.malformed == 0,
      "a sequence cut off in the middle of a step rests the other voices");

  Piece const broken = decode(
      std::vector<Token>{p(1), B, p(2), bos_token, 99, -1, p(24), H}, pitches);
  check(
      broken.malformed == 5 && broken.bars.empty() &&
          broken.steps ==
              std::vector<Step>{{1, 2, silent}, {silent, silent, silent}} &&
          broken.notes.size() == 2,
      "tokens that break the format are counted and never throw");

  // timbre and tuning
  Timbre const harmonic = make_timbre(1.0, 0.88);
  Timbre const stretched = make_timbre(1.1, 0.88);
  Tuning const twelve = equal_steps(261.6256, 12, 25);
  check(
      harmonic.partials.size() == 6 && near(harmonic.partials[2].ratio, 3.0) &&
          near(harmonic.partials[2].amplitude, 0.88 * 0.88 * 0.88) &&
          near(stretched.partials[1].ratio, std::pow(2.0, 1.1)),
      "the parametric timbre has ratios k^alpha and amplitudes decay^k");
  check(
      near(twelve.frequency(0), 261.6256) &&
          near(twelve.frequency(12), 523.2512, 1e-6) &&
          near(twelve.frequency(9), 440.0, 1e-3),
      "twelve equal steps reach the octave, and step 9 above middle c is 440");

  // roughness of two tones
  check(
      partial_roughness(440, 1, 440, 1) == 0.0 &&
          partial_roughness(440, 1, 460, 1) >
              partial_roughness(440, 1, 660, 1) &&
          partial_roughness(440, 1, 460, 0.5) ==
              partial_roughness(460, 0.5, 440, 1),
      "two tones are rough when close, smooth when equal or far apart");
  check(
      note_roughness(harmonic, 440, 440) < note_roughness(harmonic, 440, 446),
      "a unison scores lower than the same pair slightly detuned");

  // pitch table
  PitchTable const table = make_pitch_table(harmonic, twelve);
  bool symmetric = true;
  for (int32_t a = 0; a < 25; ++a) {
    for (int32_t b = 0; b < 25; ++b) {
      symmetric = symmetric && table(a, b) == table(b, a);
    }
  }
  check(symmetric, "the pitch-pair table is symmetric");
  check(
      near(
          table(3, 10),
          note_roughness(harmonic, twelve.frequency(3), twelve.frequency(10))),
      "a table entry is the roughness of its two notes");
  check(
      is_dip(table, 12) && is_dip(table, 7) && is_dip(table, 5),
      "the harmonic timbre is smoothest at the octave, fifth and fourth");

  Tuning const fine = equal_steps(261.6256, 120, 160);
  PitchTable const fine_harmonic = make_pitch_table(harmonic, fine);
  PitchTable const fine_stretched = make_pitch_table(stretched, fine);
  int32_t const octave = smoothest(fine_harmonic, 100, 150);
  int32_t const stretched_octave = smoothest(fine_stretched, 100, 150);
  check(
      octave == 120 && stretched_octave == 132,
      "stretching the partials moves the smoothest interval with them");

  // scorer
  Score const scored = score(piece, table);
  double const by_hand =
      table(0, 9) + table(0, 4) + table(0, 9) + table(4, 9) + table(0, 4);
  check(
      near(scored.roughness, by_hand) && scored.sounding_pairs == 5,
      "a piece's score sums the table over every sounding pair");
  check(
      near(scored.note_density, 8.0 / 12.0) &&
          near(scored.distinct_pitches_per_bar, (3 + 3) / 2.0),
      "the scorer reports note density and distinct pitches per bar");

  Score const silence = score(rests, table);
  check(
      silence.roughness == 0.0 && silence.sounding_pairs == 0 &&
          silence.note_density == 0.0 &&
          silence.distinct_pitches_per_bar == 0.0,
      "an all-rest piece scores zero with zero sounding pairs");

  Score const unisons = score(
      decode(std::vector<Token>{p(3), p(3), p(3), H, H, H}, pitches), table);
  check(
      unisons.sounding_pairs == 6 &&
          near(unisons.distinct_pitches_per_bar, 1) &&
          near(unisons.note_density, 1.0),
      "unisons and drones show up as one distinct pitch per bar");

  PitchTable const other = make_pitch_table(stretched, twelve);
  std::vector<Piece> const batch{piece, rests, piece};
  std::vector<PitchTable const*> const tables{&table, &table, &other};
  std::vector<Score> const scores = score(batch, tables);
  check(
      scores.size() == 3 && scores[0].roughness == scored.roughness &&
          scores[1].roughness == 0.0 &&
          scores[2].roughness != scored.roughness &&
          near(scores[2].roughness, score(piece, other).roughness),
      "a batch is scored in one call, each piece with its own timbre");

  // renderer
  Timbre const pure{{{1.0, 1.0}}};
  Tuning const from_a = equal_steps(440.0, 12, 24);
  Piece const one_note = decode(
      std::vector<Token>{p(0), R, R, H, R, R, H, R, R, H, R, R}, pitches);
  RenderSettings const settings;
  std::vector<float> const audio = render(one_note, pure, from_a, settings);

  float loudest = 0.0f;
  size_t crossings = 0;
  for (size_t i = 0; i < audio.size(); ++i) {
    loudest = std::max(loudest, std::abs(audio[i]));
    crossings += i > 0 && (audio[i - 1] < 0.0f) != (audio[i] < 0.0f) ? 1 : 0;
  }
  check(
      audio.size() == 22'050 && near(loudest, 0.9, 1e-6),
      "a half-second note renders 22,050 samples with a peak of 0.9");
  check(
      crossings >= 438 && crossings <= 442,
      "a 440 Hz note crosses zero about 440 times in half a second");
  check(
      audio.front() == 0.0f && std::abs(audio.back()) < 0.01f &&
          std::abs(audio[2'000]) + std::abs(audio[2'025]) >
              std::abs(audio[20'000]) + std::abs(audio[20'025]),
      "the envelope starts and ends near zero and decays in between");

  std::vector<float> const quiet = render(rests, harmonic, twelve);
  bool all_zero = true;
  for (float const sample : quiet) {
    all_zero = all_zero && sample == 0.0f;
  }
  check(
      quiet.size() == 3 * 5'512 + 2 && all_zero,
      "an all-rest piece renders silence of the right length");

  std::vector<float> const chord = render(piece, harmonic, twelve);
  float chord_peak = 0.0f;
  for (float const sample : chord) {
    chord_peak = std::max(chord_peak, std::abs(sample));
  }
  check(
      chord.size() == 22'050 && near(chord_peak, 0.9, 1e-6),
      "overlapping notes are mixed and scaled to the same peak");

  Timbre const too_high{{{1.0, 1.0}, {60.0, 1.0}}};
  check(
      render(one_note, too_high, from_a) == audio,
      "a partial above half the sample rate is left out");

  // dissonance curve and the choice of grid
  double const c4 = 261.6256;
  std::vector<double> const curve = dissonance_curve(harmonic, c4, 1'500);
  check(
      curve.size() == 1'501 && curve[0] == note_roughness(harmonic, c4, c4) &&
          near(curve[700], table(0, 7), 1e-9),
      "the dissonance curve gives roughness against the interval in cents");

  auto const has_dip_near = [](std::vector<Dip> const& dips, int32_t cents) {
    return std::any_of(dips.begin(), dips.end(), [&](Dip const& dip) {
      return std::abs(dip.cents - cents) <= 3;
    });
  };
  std::vector<Dip> const harmonic_dips = consonant_intervals(curve);
  check(
      has_dip_near(harmonic_dips, 498) && has_dip_near(harmonic_dips, 702) &&
          has_dip_near(harmonic_dips, 1'200) &&
          has_dip_near(harmonic_dips, 386),
      "the harmonic timbre predicts the just third, fourth, fifth and octave");

  std::vector<Dip> const stretched_dips =
      consonant_intervals(dissonance_curve(stretched, c4, 1'500));
  check(
      has_dip_near(stretched_dips, 772) &&
          has_dip_near(stretched_dips, 1'320) &&
          !has_dip_near(stretched_dips, 702) &&
          !has_dip_near(stretched_dips, 1'200),
      "the stretched timbre predicts the same intervals stretched by alpha");

  double worst_on_twelve = 1.0;
  for (Dip const& dip : stretched_dips) {
    worst_on_twelve =
        std::min(worst_on_twelve, kept_on_grid(stretched, c4, dip, 12));
  }
  check(
      worst_on_twelve < 0.1,
      "twelve steps per octave miss smooth intervals of the stretched timbre");

  double worst_on_fine = 1.0;
  size_t dips_checked = 0;
  for (double const alpha : {0.9, 1.0, 1.05, 1.1, 1.15, 1.2}) {
    Timbre const timbre = make_timbre(alpha, 0.88);
    for (Dip const& dip :
         consonant_intervals(dissonance_curve(timbre, c4, 1'600))) {
      worst_on_fine = std::min(
          worst_on_fine, kept_on_grid(timbre, c4, dip, fine_steps_per_octave));
      ++dips_checked;
    }
  }
  check(
      worst_on_fine >= 0.7 && dips_checked >= 30,
      "the fine grid keeps at least 70% of every smooth interval of six timbres");

  Tuning const grid = fine_grid();
  check(
      grid.pitch_count == 481 && near(grid.frequency(0), 65.4064) &&
          near(grid.frequency(480), 65.4064 * 16, 1e-6) &&
          near(grid.frequency(210), twelve.frequency(-3), 1e-6),
      "the fine grid spans four octaves, with ten steps to a semitone");

  // generator
  GeneratorSettings const style = generator_settings(grid);
  std::mt19937_64 rng{11};
  std::vector<Token> const written = generate(rng, style);
  Piece const made = decode(written, grid.pitch_count);
  check(
      written.size() == 1 + 4 + 4 * 16 * 3 && written.front() == bos_token &&
          made.malformed == 0 && made.steps.size() == 64 &&
          made.bars == std::vector<uint32_t>{0, 16, 32, 48} &&
          !made.notes.empty(),
      "a generated piece is well-formed: four bars of sixteen steps");

  std::mt19937_64 again{11};
  std::mt19937_64 different{12};
  check(
      generate(again, style) == written &&
          generate(different, style) != written,
      "the generator repeats for a seed and differs across seeds");

  // statistics over many pieces
  size_t const pieces = 400;
  std::array<double, voice_count> total_length{};
  std::array<size_t, voice_count> notes{};
  std::array<size_t, 12> interval_bins{};
  size_t intervals = 0;
  size_t repeated_bars = 0;
  size_t later_bars = 0;
  bool in_range = true;
  bool all_well_formed = true;

  for (size_t n = 0; n < pieces; ++n) {
    std::vector<Token> const tokens = generate(rng, style);
    Piece const p = decode(tokens, grid.pitch_count);
    all_well_formed =
        all_well_formed && p.malformed == 0 && p.steps.size() == 64;

    for (NoteEvent const& note : p.notes) {
      total_length[note.voice] += note.length;
      ++notes[note.voice];
      in_range = in_range && note.pitch >= style.voices[note.voice].low &&
          note.pitch <= style.voices[note.voice].high;
    }

    for (Step const& step : p.steps) {
      for (size_t i = 0; i < voice_count; ++i) {
        for (size_t j = i + 1; j < voice_count; ++j) {
          if (step[i] != silent && step[j] != silent) {
            ++interval_bins[static_cast<size_t>(
                ((step[j] - step[i]) % 120 + 120) % 120 / 10)];
            ++intervals;
          }
        }
      }
    }

    // a bar repeats if a voice holds, note for note, what it held a bar before
    for (size_t v = 0; v < voice_count; ++v) {
      for (size_t bar = 1; bar < 4; ++bar) {
        bool same_rhythm = true;
        for (size_t t = 0; t < 16; ++t) {
          size_t const here = 1 + (bar + 1) + (bar * 16 + t) * 3 + v;
          size_t const before = here - 16 * 3 - 1;
          bool const struck_here = tokens[here] >= first_pitch_token;
          bool const struck_before = tokens[before] >= first_pitch_token;
          same_rhythm = same_rhythm && struck_here == struck_before &&
              (struck_here || tokens[here] == tokens[before]);
        }
        repeated_bars += same_rhythm ? 1 : 0;
        ++later_bars;
      }
    }
  }

  check(
      all_well_formed && in_range,
      "every generated piece decodes cleanly and keeps each voice in its range");

  double const bass_length = total_length[0] / static_cast<double>(notes[0]);
  double const top_length = total_length[2] / static_cast<double>(notes[2]);
  check(
      bass_length > 2.0 * top_length,
      "the bass moves in longer notes than the top voice");

  double const repeat_share =
      static_cast<double>(repeated_bars) / static_cast<double>(later_bars);
  check(
      repeat_share > 0.15 && repeat_share < 0.6,
      "bars often repeat the rhythm of the bar before, but not always");

  size_t const fewest =
      *std::min_element(interval_bins.begin(), interval_bins.end());
  size_t const most =
      *std::max_element(interval_bins.begin(), interval_bins.end());
  check(
      intervals > 50'000 &&
          static_cast<double>(most) < 1.15 * static_cast<double>(fewest),
      "no interval between voices is favoured: the data carries no harmony");

  // corpus: a made-up source of two pieces, both in plain major chords
  std::filesystem::path const folder = argc > 1
      ? std::filesystem::path(argv[1])
      : std::filesystem::temp_directory_path();
  std::string const corpus_path = (folder / "test_corpus.txt").string();
  {
    std::ofstream file{corpus_path};
    file << "piece first 32\nbars 0 16\n";
    // bass on c, a middle voice on e and g, the top an octave above the bass
    int const roots[] = {48, 53, 55, 48};
    for (int chord = 0; chord < 4; ++chord) {
      int const at = chord * 8;
      file << "note 0 " << at << " 8 " << roots[chord] << "\n";
      file << "note 1 " << at << " 4 " << roots[chord] + 4 << "\n";
      file << "note 1 " << at + 4 << " 4 " << roots[chord] + 7 << "\n";
      file << "note 2 " << at << " 8 " << roots[chord] + 7 << "\n";
      file << "note 3 " << at << " 2 " << roots[chord] + 12 << "\n";
      file << "note 3 " << at + 2 << " 6 " << roots[chord] + 16 << "\n";
    }
    file << "piece second 16\nbars 0 4\n"
         << "note 0 0 16 50\nnote 1 4 12 57\nnote 2 0 16 62\n";
  }
  std::vector<SourcePiece> const corpus = load_corpus(corpus_path.c_str());
  check(
      corpus.size() == 2 && corpus[0].name == "first" &&
          corpus[0].steps == 32 &&
          corpus[0].bars == std::vector<uint32_t>{0, 16} &&
          corpus[0].notes.size() == 24 && corpus[1].notes.size() == 3 &&
          corpus[1].notes[1].voice == 1 && corpus[1].notes[1].start == 4 &&
          corpus[1].notes[1].length == 12 && corpus[1].notes[1].midi == 57 &&
          load_corpus("/no/such/file").empty(),
      "a corpus file is read as pieces with bars and notes");

  ExcerptSettings as_written;
  as_written.steps = 32;
  as_written.remove_harmony = false;
  Piece const plain = decode(excerpt(rng, corpus[0], grid, as_written), 481);
  check(
      plain.malformed == 0 && plain.steps.size() == 32 &&
          plain.bars == std::vector<uint32_t>{0, 16} &&
          plain.steps[0][0] == 120 && plain.steps[0][2] == 240 &&
          plain.steps[2][2] == 280 &&
          (plain.steps[0][1] == 160 || plain.steps[0][1] == 190) &&
          plain.notes.size() >= 12,
      "an excerpt as written puts each note on the grid at ten steps a semitone");

  ExcerptSettings one_bar;
  one_bar.steps = 16;
  bool starts_on_bars = true;
  for (int n = 0; n < 20; ++n) {
    Piece const cut = decode(excerpt(rng, corpus[0], grid, one_bar), 481);
    starts_on_bars = starts_on_bars && cut.steps.size() == 16 &&
        cut.bars == std::vector<uint32_t>{0} && cut.malformed == 0;
  }
  check(
      starts_on_bars,
      "an excerpt starts at a bar line and has the length asked");

  // removing the harmony keeps rhythm and contour and flattens the intervals
  ExcerptSettings scrubbed;
  scrubbed.steps = 32;
  std::array<size_t, 12> before{};
  std::array<size_t, 12> after{};
  bool same_rhythm = true;
  bool same_contour = true;
  bool steps_off_scale = false;

  for (int n = 0; n < 3'000; ++n) {
    std::mt19937_64 twin = rng;
    Piece const kept = decode(excerpt(twin, corpus[0], grid, as_written), 481);
    Piece const moved = decode(excerpt(rng, corpus[0], grid, scrubbed), 481);

    same_rhythm = same_rhythm && kept.notes.size() == moved.notes.size();
    for (size_t i = 0; same_rhythm && i < kept.notes.size(); ++i) {
      NoteEvent const& a = kept.notes[i];
      NoteEvent const& b = moved.notes[i];
      same_rhythm =
          a.voice == b.voice && a.start == b.start && a.length == b.length;
    }

    std::array<int32_t, voice_count> last_kept{silent, silent, silent};
    std::array<int32_t, voice_count> last_moved{silent, silent, silent};
    for (size_t i = 0; same_rhythm && i < kept.notes.size(); ++i) {
      size_t const v = kept.notes[i].voice;
      if (last_kept[v] != silent) {
        int32_t const was = kept.notes[i].pitch - last_kept[v];
        int32_t const is = moved.notes[i].pitch - last_moved[v];
        same_contour =
            same_contour && (was > 0) == (is > 0) && (was < 0) == (is < 0);
        steps_off_scale = steps_off_scale || is % 10 != 0;
      }
      last_kept[v] = kept.notes[i].pitch;
      last_moved[v] = moved.notes[i].pitch;
    }

    for (auto const& [counted, heard] :
         {std::pair{&before, &kept}, std::pair{&after, &moved}}) {
      for (Step const& step : heard->steps) {
        for (size_t i = 0; i < voice_count; ++i) {
          for (size_t j = i + 1; j < voice_count; ++j) {
            ++(*counted)[static_cast<size_t>(
                ((step[j] - step[i]) % 120 + 120) % 120 / 10)];
          }
        }
      }
    }
  }

  check(
      same_rhythm && same_contour,
      "removing the harmony keeps every note's rhythm and direction");
  check(
      steps_off_scale,
      "removing the harmony takes melodic steps off the scale");
  check(
      *std::min_element(before.begin(), before.end()) == 0 &&
          static_cast<double>(*std::max_element(after.begin(), after.end())) <
              1.2 *
                  static_cast<double>(
                      *std::min_element(after.begin(), after.end())),
      "chords that used a few intervals use every interval equally afterwards");

  // wav writer
  std::vector<float> const five{0.0f, 1.0f, -1.0f, 0.5f, 2.0f};
  std::vector<uint8_t> const wav = wav_bytes(five, 44'100);
  auto const u16_at = [&](size_t i) {
    return static_cast<uint32_t>(wav[i]) |
        static_cast<uint32_t>(wav[i + 1]) << 8;
  };
  auto const u32_at = [&](size_t i) { return u16_at(i) | u16_at(i + 2) << 16; };
  auto const i16_at = [&](size_t i) {
    return static_cast<int16_t>(static_cast<uint16_t>(u16_at(i)));
  };
  check(
      wav.size() == 44 + 10 && std::memcmp(wav.data(), "RIFF", 4) == 0 &&
          u32_at(4) == 36 + 10 &&
          std::memcmp(wav.data() + 8, "WAVEfmt ", 8) == 0 &&
          std::memcmp(wav.data() + 36, "data", 4) == 0 && u32_at(40) == 10,
      "a wav file is a 44-byte header followed by two bytes per sample");
  check(
      u32_at(16) == 16 && u16_at(20) == 1 && u16_at(22) == 1 &&
          u32_at(24) == 44'100 && u32_at(28) == 88'200 && u16_at(32) == 2 &&
          u16_at(34) == 16,
      "the header says mono, 16-bit pcm at the given sample rate");
  check(
      i16_at(44) == 0 && i16_at(46) == 32'767 && i16_at(48) == -32'767 &&
          i16_at(50) == 16'384 && i16_at(52) == 32'767,
      "samples are scaled to 16 bits, little-endian, and clipped at full scale");

  std::string const path = (argc > 1 ? std::filesystem::path(argv[1])
                                     : std::filesystem::temp_directory_path()) /
      "test_audio_chord.wav";
  bool const wrote = write_wav(path.c_str(), chord, settings.sample_rate);
  std::vector<uint8_t> read_back;
  if (std::FILE* const file = std::fopen(path.c_str(), "rb")) {
    uint8_t buffer[4096];
    for (size_t n; (n = std::fread(buffer, 1, sizeof buffer, file)) > 0;) {
      read_back.insert(read_back.end(), buffer, buffer + n);
    }
    std::fclose(file);
  }
  check(
      wrote && read_back == wav_bytes(chord, settings.sample_rate) &&
          read_back.size() == 44 + 2 * 22'050,
      "write_wav writes exactly those bytes to a file");
  check(
      !write_wav("/no/such/folder/out.wav", chord, settings.sample_rate),
      "write_wav reports a path it cannot write");

  return failures == 0 ? 0 : 1;
}
