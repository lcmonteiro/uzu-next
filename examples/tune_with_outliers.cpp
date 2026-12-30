/// ===============================================================================================
/// @file
///
/// @brief Tuning a system with an error of one's own.
///
/// The motor of `tune_system.cpp`, but its speed sensor now and then reads something absurd. The
/// squared error, which `uzu::tuner` uses unless told otherwise, is pulled far off by those. Here
/// it is given one in which a reading that is far out costs no more for being further.
/// ===============================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "uzu.h"

namespace {

template <class T>
class motor {
 public:
  static constexpr std::size_t parameters = 2;  // gain, rate

  explicit motor(const std::array<T, parameters> &params) : gain_{params[0]}, rate_{params[1]} {
  }

  void input(double voltage) {
    voltage_ = voltage;
  }

  void step() {
    speed_ = speed_ + rate_ * (gain_ * voltage_ - speed_);
  }

  auto output() const -> T {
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

/// @brief A recording in which one reading in ten is 8 too high.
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
    real.input(voltage);
    real.step();
    const double wrong = between(0.0, 1.0) < 0.1 ? 8.0 : 0.0;
    out[i] = {voltage, real.output() + between(-0.05, 0.05) + wrong};
  }
  return out;
}

/// @brief What an output costs: the graph's own kernel, which stops growing once far from its
/// sigma.
struct capped {
  template <class T>
  auto operator()(const T &speed, double expected) const {
    return uzu::kernel::radial(speed - expected, 0.5);
  }
};

/// @brief The parameters that suit a recording best, by the error @p Error.
template <class Error>
auto tuned(const std::array<double, 2> &guess, const std::vector<sample> &recording) {
  auto tuner = uzu::tuner<motor, Error>{guess};
  for (int pass = 0; pass < 200; ++pass) {
    for (const auto &[voltage, speed] : recording) {
      tuner.input(voltage, speed);
      tuner.step();
    }
    tuner.update();
  }
  return tuner.best().params;
}

}  // namespace

auto main() -> int {
  const auto recording = record(1, 500);
  const auto guess = std::array{1.0, 0.1};

  const auto squared = tuned<uzu::squared_error>(guess, recording);
  const auto robust = tuned<capped>(guess, recording);
  std::printf("              gain   rate\n");
  std::printf("true          %.3f  %.3f\n", truth[0], truth[1]);
  std::printf("squared error %.3f  %.3f\n", squared[0], squared[1]);
  std::printf("our own       %.3f  %.3f\n", robust[0], robust[1]);

  const bool found =
      std::fabs(robust[0] - truth[0]) < 0.02 && std::fabs(robust[1] - truth[1]) < 0.02;
  return found ? 0 : 1;
}
