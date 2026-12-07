#pragma once
#include <array>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

namespace racing_mcts {
enum Setting {
    LapLength,
    LineCount,
    SampleCount,
    StepSeconds,
    BudgetMilliseconds,
    MaxBraking,
    BrakeLowScale,
    BrakeFullSpeed,
    BrakeExponent,
    ReferenceSpeed,
    EngineAcceleration,
    RollingResistance,
    Drag,
    LateralGrip,
    Downforce,
    SpeedGain,
    NormalCap,
    BoostCap,
    OpponentSwitchRate,
    PassClearance,
    LeaderSpeedRamp,
    LineChangeSeconds,
    SettingCount,
};
constexpr int MaxCars = 16;
constexpr int MaxLines = 13;
constexpr std::array<double, 16> LeaderPaces{
    0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0,
};
constexpr int MaxActions = MaxLines + static_cast<int>(LeaderPaces.size()) + 1;
constexpr int StateWidth = 26;
struct TrafficMotion {
    double x = 0, y = 0, vx = 0, vy = 0, heading = 0, yaw_rate = 0, speed = 0;
};
struct Car {
    double station = 0, speed = 0;
    int source = 0, target = 0;
    double switch_start = 0, switch_length = 0, residual = 0, lateral_speed = 0;
    int mode = 0;
    double acceleration = 0, observed_lane = 0, observed_lane_rate = 0;
    TrafficMotion motion{};
    double brake = 0;
    bool motion_forecast = false, passing_forecast = false;
    bool replannable = false;
    std::array<double, 2> switch_offset{}, switch_slope{};
};
enum class PassPhase { Ready, Approach, Alongside, Clear, Abort };
struct State {
    std::array<Car, MaxCars> cars;
    std::array<int, MaxCars> order{};
    std::array<int, MaxCars> clear_order{};
    std::array<bool, MaxCars> pass_pending{};
    int count = 0;
    double elapsed = 0, attack_until = 0;
    double leader_pace = 1, pace_target = 1, lead_seconds = 0, brake_remaining = 0;
    bool terminal = false;
    bool can_switch = true, maneuver = false, following = false;
};
struct Pose {
    double x, y, heading, lane;
};
struct Node {
    int visits = 0;
    std::array<int, MaxActions> counts{};
    std::array<double, MaxActions> sums{};
    std::vector<int> actions;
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
            const double *tracking_errors, const double *planned_offsets, const double *lane_bounds);
    void Search(const double *input, int count, const double *beliefs, std::uint64_t seed, double *output);
    int Continue(const double *input, int count, const int *intents) const;
    bool PredictContact(const double *input, int count, const int *intents, int line, int steps) const;

  private:
    std::array<double, SettingCount> settings_;
    const double *paths_, *target_speeds_, *positions_, *offsets_, *speeds_, *factors_, *curvature_, *centre_,
        *node_scales_, *native_laps_, *tracking_errors_, *planned_offsets_, *lane_bounds_;
    std::array<double, 481> stopping_{};
    std::vector<Node> nodes_;
    std::unordered_map<Edge, int, EdgeHash> children_;
    mutable std::mt19937_64 random_;
    int lines_, samples_;
    double Sample(const double *table, int line, double station, int components = 1, int component = 0) const;
    double Blend(const Car &car, double station) const;
    std::array<double, 2> SwitchCorrection(const Car &car, double station) const;
    std::array<double, 2> TrackNormal(double station) const;
    Pose Geometry(const Car &car, double station) const;
    double PathCurvature(const Car &car, double station, double span) const;
    Car Switch(const Car &car, int line) const;
    double Residual(const Car &car, double elapsed) const;
    double Lane(const Car &car, double station, double elapsed) const;
    Pose Position(const Car &car, double station, double elapsed, bool heading = true) const;
    double Profile(const Car &car, double station, double pace) const;
    double OpponentProfile(const Car &car, double station, double cap) const;
    double LeaderCap(const State &state, int index) const;
    bool PaceLeader(const State &state) const;
    int BrakeAction() const;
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
    double SwitchProgressLoss(const Car &car, double acceleration, double drive) const;
    double Advance(State &state, int action, bool uncertain = true) const;
    PassPhase Phase(const State &state) const;
    double ManeuverBrake(const State &state, const std::array<Pose, MaxCars> &poses) const;
    void ManeuverActions(const State &state, Node &node) const;
    void Actions(const State &state, Node &node, bool root);
    std::uint64_t Observation(const State &state) const;
    int Continuation(const State &state) const;
    double DecisionDuration(const State &state) const;
    double PlanStep(State &state, int action) const;
    double Rollout(State state) const;
    double Simulate(State state, int node);
};
} // namespace racing_mcts
extern "C" {
int mcts_abi_version();
void *mcts_create(const double *, int, const double *, const double *, const double *, const double *,
                  const double *, const double *, const double *, const double *, const double *,
                  const double *, const double *, const double *, const double *);
void mcts_destroy(void *);
int mcts_continue(void *, const double *, int, const int *);
int mcts_search(void *, const double *, int, const double *, std::uint64_t, double *);
int mcts_predict_contact(void *, const double *, int, const int *, int, int);
const char *mcts_error();
}
