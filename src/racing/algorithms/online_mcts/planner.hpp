#pragma once
#include <array>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

namespace racing_mcts {
enum Setting {
    LapLength = 0,
    LineCount = 1,
    SampleCount = 2,
    StepSeconds = 3,
    HorizonSteps = 4,
    IterationLimit = 5,
    BudgetMilliseconds = 6,
    Exploration = 7,
    PassReward = 8,
    CollisionPenalty = 9,
    SwitchCost = 10,
    MaxBraking = 11,
    BrakeLowScale = 12,
    BrakeFullSpeed = 13,
    BrakeExponent = 14,
    ReferenceSpeed = 15,
    EngineAcceleration = 16,
    RollingResistance = 17,
    Drag = 18,
    LateralGrip = 19,
    Downforce = 20,
    SpeedGain = 21,
    NormalCap = 22,
    BoostCap = 23,
    BoostDistance = 24,
    OpponentSwitchRate = 25,
    NormalSpeedPenalty = 26,
    ProgressReward = 27,
    DiscountSeconds = 28,
    BodyMargin = 29,
    ReactionSeconds = 30,
    LossPenalty = 31,
    TailSteps = 32,
    PassingPrior = 33
};
constexpr int MaxCars = 16;
constexpr int MaxLines = 50;
constexpr int MaxActions = 100;
constexpr int StateWidth = 11;
struct Car {
    double station = 0, speed = 0;
    int source = 0, target = 0;
    double switch_start = 0, switch_length = 0, residual = 0, lateral_speed = 0;
    int mode = 0;
};
struct State {
    std::array<Car, MaxCars> cars;
    std::array<int, MaxCars> order{};
    int count = 0;
    double elapsed = 0;
    bool terminal = false;
    bool can_switch = true;
};
struct Pose {
    double x, y, heading, lane;
};
struct Node {
    int visits = 0;
    std::array<int, MaxActions> counts{};
    std::array<double, MaxActions> sums{};
    std::vector<int> actions;
    std::array<int, 2> passing{-1, -1};
};
struct Comparison {
    double baseline, candidate;
};
struct Edge {
    int parent, action;
    std::uint64_t observation;
    bool operator==(const Edge &other) const;
};
struct EdgeHash {
    std::size_t operator()(const Edge &edge) const;
};
class Planner {
  public:
    Planner(const double *settings, const double *paths, const double *target_speeds, const double *positions,
            const double *offsets, const double *speeds, const double *factors, const double *curvature,
            const double *centre, const double *node_scales, const double *native_laps,
            const double *tracking_errors);
    void Search(const double *input, int count, const double *beliefs, std::uint64_t seed, double *output);
    void Predict(const double *input, int count, const int *intents, int action, int steps,
                 bool follow_policy, double *output);

    void Compare(const double *input, int count, const int *intents, int action, std::uint64_t seed,
                 double *output);

  private:
    std::array<double, 34> settings_;
    const double *paths_, *target_speeds_, *positions_, *offsets_, *speeds_, *factors_, *curvature_, *centre_,
        *node_scales_, *native_laps_, *tracking_errors_;
    std::array<double, 481> stopping_{};
    std::vector<Node> nodes_;
    std::unordered_map<Edge, int, EdgeHash> children_;
    mutable std::mt19937_64 random_;
    int lines_, samples_;
    int maximum_depth_ = 0;
    double Sample(const double *table, int line, double station, int components = 1, int component = 0) const;
    double Blend(const Car &car, double station) const;
    Pose Geometry(const Car &car, double station) const;
    double Residual(const Car &car, double elapsed) const;
    double Lane(const Car &car, double station, double elapsed) const;
    Pose Position(const Car &car, double station, double elapsed, bool heading = true) const;
    double Profile(const Car &car, double station) const;
    double Braking(double speed) const;
    double Stopping(double speed) const;
    double SafeSpeed(double available, double reaction) const;
    double TrafficLimit(const State &state, int car, const std::array<Pose, MaxCars> &positions) const;
    bool Eligible(const State &state, int car) const;
    bool CanChange(const State &state, int car) const;
    bool LateralFeasible(const State &state, int line, int car) const;
    bool Feasible(const State &state, int line, int car = 0) const;
    bool Equivalent(int first, int second, const State &state) const;
    bool Contact(const Pose &first, const Pose &second) const;
    State Initial(const double *input, int count, const int *intents) const;
    double Advance(State &state, int action, bool uncertain = true) const;
    int PassingSide(const State &state, int line) const;
    void Actions(const State &state, Node &node, bool root);
    std::uint64_t Observation(const State &state) const;
    int Continuation(const State &state) const;
    double DecisionDuration(const State &state) const;
    double PlanStep(State &state, int action) const;
    double Rollout(State state) const;
    double PolicyValue(State state, int action) const;
    double CandidateValue(const State &state, int action, const std::mt19937_64 &future,
                          const std::mt19937_64 &next) const;
    Comparison CompareRollouts(const State &state, int action) const;
    double Simulate(State state, int node, int depth);
};
} // namespace racing_mcts
extern "C" {
int mcts_abi_version();
void *mcts_create(const double *, const double *, const double *, const double *, const double *,
                  const double *, const double *, const double *, const double *, const double *,
                  const double *, const double *);
void mcts_destroy(void *);
int mcts_search(void *, const double *, int, const double *, std::uint64_t, double *);
int mcts_predict(void *, const double *, int, const int *, int, int, int, double *);
int mcts_compare(void *, const double *, int, const int *, int, std::uint64_t, double *);
const char *mcts_error();
}
