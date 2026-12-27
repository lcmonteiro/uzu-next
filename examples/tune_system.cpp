/// ===============================================================================================
/// @file
///
/// @brief Tuning a system that is only ever given an input, stepped and read.
///
/// A motor is told a voltage and answers with a speed, a step at a time. It was recorded: the
/// voltage it was given at every step, and the speed a noisy sensor read. `uzu::tune` finds the
/// gain and the rate that make the model answer as the motor did, and a recording it did not
/// learn from says whether they hold.
/// ===============================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "uzu.h"

namespace {

/// @brief The system. Whatever depends on a parameter is a `T`, which is all the tuner asks.
template <class T>
class motor {
 public:
  explicit motor(const std::array<T, 2> &params) : gain_{params[0]}, rate_{params[1]} {
  }

  void set_input(double voltage) {
    voltage_ = voltage;
  }

  void step() {
    speed_ = speed_ + rate_ * (gain_ * voltage_ - speed_);
  }

  auto get_output() const -> T {
    return speed_;
  }

 private:
  T gain_;
  T rate_;
  T speed_{};
  double voltage_{};
};

struct sample {
  double voltage;
  double speed;
};

constexpr auto truth = std::array{2.0, 0.3};
constexpr double noise = 0.05;

/// @brief A recording of the real motor, its voltage changed every 25 steps.
auto record(unsigned seed, std::size_t steps) -> std::vector<sample> {
  std::mt19937 bits(seed);
  const auto between = [&bits](double low, double high) {
    return low + (high - low) * static_cast<double>(bits()) / 4294967296.0;
  };

  auto real = motor<double>{truth};
  auto out = std::vector<sample>(steps);
  double voltage = 0.0;
  for (std::size_t i = 0; i < steps; ++i) {
    if (i % 25 == 0) {
      voltage = between(-1.0, 1.0);
    }
    real.set_input(voltage);
    real.step();
    out[i] = {voltage, real.get_output() + between(-noise, noise)};
  }
  return out;
}

}  // namespace

auto main() -> int {
  const auto recordings = std::vector{record(1, 200), record(2, 500), record(3, 350)};
  const auto unseen = record(4, 1000);

  const auto guess = std::array{1.0, 0.1};
  const auto best = uzu::tune<motor>(guess, recordings);

  const double before = std::sqrt(uzu::replay_error<motor>(guess, unseen));
  const double after = std::sqrt(uzu::replay_error<motor>(best.params, unseen));
  std::printf(
      "tuned gain %.3f (true %.3f), rate %.3f (true %.3f)\n",
      best.params[0],
      truth[0],
      best.params[1],
      truth[1]);
  std::printf("a recording not learnt from: %.3f off before, %.3f after\n", before, after);

  const bool found =
      std::fabs(best.params[0] - truth[0]) < 0.02 && std::fabs(best.params[1] - truth[1]) < 0.02;
  return found ? 0 : 1;
}
