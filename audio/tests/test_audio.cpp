#include <cstdint>
#include <cstdio>
#include <vector>

#include "notes.h"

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

static_assert(p(0) == 4 && p(23) == 27);
static_assert(vocabulary_size(pitches) == 28);

} // namespace

int main() {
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

  return failures == 0 ? 0 : 1;
}
