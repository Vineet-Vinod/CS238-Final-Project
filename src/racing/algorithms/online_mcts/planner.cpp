#include "planner.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace racing_mcts {
namespace {
constexpr int HorizonSteps = 120;
constexpr int IterationLimit = 16;
constexpr double Exploration = 3;
constexpr double PassReward = 6;
constexpr double CollisionPenalty = 10;
constexpr double SwitchCost = 0.45;
constexpr double BoostDistance = 500;
constexpr double ProgressReward = 0.04;
constexpr double DiscountSeconds = 12;
constexpr double BodyMargin = 6.8;
constexpr double ReactionSeconds = 0.22;
constexpr int TailSteps = 5;
constexpr double PassSetupReward = 0.35;
constexpr double ClosingReward = 0.075;
constexpr double OpponentBrakeLead = 10;
constexpr double LeadGapPenalty = 0.02;
constexpr double LeadGapTarget = 45;
constexpr double SideBySideGap = 2.6;
constexpr double MotionForecastSeconds = 0.85;
constexpr double ContactForecastSeconds = 0.75;

double TrafficPreview(double gap, double closing, double braking) {
    if (gap <= 0 || gap >= 40) {
        return -1;
    }
    const double room = std::max(0.0, gap - 5.8);
    const double preview = std::min(0.75,
        2 * room / std::max(1.0, closing + std::sqrt(closing * closing - 2 * braking * room)));
    return room > closing * preview - 0.5 * braking * preview * preview + 0.1 * closing ? -1 : preview;
}
double TrafficBrake(double gap, double closing, double braking, double preview, double separation,
                    double predicted) {
    if (separation * predicted > 0 && std::min(std::abs(separation), std::abs(predicted)) >= SideBySideGap) {
        return 0;
    }
    const double room = std::max(0.0, gap - 5.8);
    const double rate = std::max(0.0, closing - braking * preview);
    const double required = rate * rate / std::max(0.5, 2 * (room - 0.1 * rate));
    return std::min(1.0, required / 12);
}
std::array<double, 3> ForecastFootprint(const TrafficMotion &car, double acceleration, double time) {
    const double heading_change = time * car.yaw_rate;
    const double c = std::cos(0.5 * heading_change), s = std::sin(0.5 * heading_change);
    const double scale = time * std::max(0.1, 1 + 0.5 * time * acceleration / std::max(1.0, car.speed));
    return {car.x + (car.vx * c - car.vy * s) * scale, car.y + (car.vx * s + car.vy * c) * scale,
            car.heading + heading_change};
}
bool FootprintsOverlap(const std::array<double, 3> &a, const std::array<double, 3> &b) {
    constexpr double half_length = 83.6 / 34, half_width = 34.4 / 34;
    const double dx = b[0] - a[0], dy = b[1] - a[1];
    if (dx * dx + dy * dy > 4 * (half_length * half_length + half_width * half_width)) {
        return false;
    }
    const double c = std::cos(a[2]), s = std::sin(a[2]), d = std::cos(b[2]), e = std::sin(b[2]);
    const std::array<std::array<double, 2>, 4> axes{{{c, s}, {-s, c}, {d, e}, {-e, d}}};
    for (const auto &[nx, ny] : axes) {
        const double length = std::abs(nx * c + ny * s) + std::abs(nx * d + ny * e);
        const double width = std::abs(ny * c - nx * s) + std::abs(ny * d - nx * e);
        if (std::abs(dx * nx + dy * ny) >= half_length * length + half_width * width) {
            return false;
        }
    }
    return true;
}
double SweptBrake(double gap, const TrafficMotion &ego, const TrafficMotion &other,
                  double ego_brake, double other_acceleration) {
    constexpr double horizon = 0.7;
    if (gap <= 0 || gap >= 28) {
        return 0;
    }
    for (int step = 1; step <= 5; ++step) {
        const double time = horizon * step / 5;
        if (FootprintsOverlap(ForecastFootprint(ego, -15 * ego_brake, time),
                              ForecastFootprint(other, other_acceleration, time))) {
            return 0.8;
        }
    }
    return 0;
}
double OpenLane(double separation) {
    double room = std::clamp((std::abs(separation) - 2.2) / 1.0, 0.0, 1.0);
    double wide = std::clamp((std::abs(separation) - 4.0) / 4.0, 0.0, 1.0);
    return room * (1 - 0.5 * wide);
}

double Signed(double first, double second, double lap) {
    double delta = std::fmod(first - second + lap * 1.5, lap);
    if (delta < 0) {
        delta += lap;
    }
    return delta - lap * 0.5;
}
double Smooth(double value) {
    double t = std::clamp(value, 0.0, 1.0);
    return t * t * t * (10 + t * (-15 + 6 * t));
}
} // namespace
bool Edge::operator==(const Edge &other) const {
    return parent == other.parent && action == other.action && observation == other.observation;
}
std::size_t EdgeHash::operator()(const Edge &edge) const {
    return edge.observation ^ (static_cast<std::uint64_t>(edge.parent) << 32) ^
           (static_cast<std::uint64_t>(edge.action) << 48);
}
Planner::Planner(const double *settings, const double *paths, const double *target_speeds,
                 const double *positions, const double *offsets, const double *speeds, const double *factors,
                 const double *curvature, const double *centre, const double *node_scales,
                 const double *native_laps, const double *tracking_errors, const double *planned_offsets,
                 const double *lane_bounds)
    : paths_(paths), target_speeds_(target_speeds), positions_(positions), offsets_(offsets), speeds_(speeds),
      factors_(factors), curvature_(curvature), centre_(centre), node_scales_(node_scales),
      native_laps_(native_laps), tracking_errors_(tracking_errors), planned_offsets_(planned_offsets),
      lane_bounds_(lane_bounds),
      lines_(static_cast<int>(settings[LineCount])), samples_(static_cast<int>(settings[SampleCount])) {
    std::copy_n(settings, settings_.size(), settings_.begin());
    if (lines_ < 1 || lines_ > MaxLines || samples_ < 64) {
        throw std::invalid_argument("Invalid MCTS model dimensions");
    }
    nodes_.reserve(IterationLimit + 1);
    for (int i = 1; i <= 480; ++i) {
        double lower = (i - 1) * 0.25, upper = i * 0.25;
        stopping_[i] = stopping_[i - 1] + 0.125 * (lower / Braking(lower) + upper / Braking(upper));
    }
}
double Planner::Sample(const double *table, int line, double station, int components, int component) const {
    double wrapped = std::fmod(station, settings_[LapLength]);
    if (wrapped < 0) {
        wrapped += settings_[LapLength];
    }
    double coordinate = wrapped * samples_ / settings_[LapLength];
    int first = static_cast<int>(coordinate) % samples_, second = (first + 1) % samples_;
    double weight = coordinate - std::floor(coordinate);
    return table[(line * samples_ + first) * components + component] * (1 - weight) +
           table[(line * samples_ + second) * components + component] * weight;
}
double Planner::Blend(const Car &car, double station) const {
    if (car.source == car.target || car.switch_length <= 0) {
        return 1;
    }
    return Smooth((station - car.switch_start) / car.switch_length);
}
double Planner::Residual(const Car &car, double elapsed) const {
    return (car.residual + car.lateral_speed * elapsed) * (1 - Smooth(elapsed / 2));
}
std::array<double, 2> Planner::SwitchCorrection(const Car &car, double station) const {
    if (car.source == car.target) {
        return {};
    }
    double u = (station - car.switch_start) / car.switch_length;
    double offset = 1 - Smooth(u);
    double remaining = 1 - u;
    double slope = u > 0 && u < 1 ? u * remaining * remaining * remaining * (1 + 3 * u) : std::min(0.0, u);
    slope *= car.switch_length;
    return {offset * car.switch_offset[0] + slope * car.switch_slope[0],
            offset * car.switch_offset[1] + slope * car.switch_slope[1]};
}
std::array<double, 2> Planner::TrackNormal(double station) const {
    double tx = Sample(centre_, 0, station + 2, 2, 0) - Sample(centre_, 0, station - 2, 2, 0);
    double ty = Sample(centre_, 0, station + 2, 2, 1) - Sample(centre_, 0, station - 2, 2, 1);
    double length = std::max(0.001, std::hypot(tx, ty));
    return {-ty / length, tx / length};
}
Pose Planner::Geometry(const Car &car, double station) const {
    if (car.replannable) {
        auto correction = SwitchCorrection(car, station);
        return {Sample(paths_, car.target, station, 2, 0) + correction[0],
                Sample(paths_, car.target, station, 2, 1) + correction[1], 0, 0};
    }
    double weight = Blend(car, station);
    return {Sample(paths_, car.source, station, 2, 0) * (1 - weight) +
                Sample(paths_, car.target, station, 2, 0) * weight,
            Sample(paths_, car.source, station, 2, 1) * (1 - weight) +
                Sample(paths_, car.target, station, 2, 1) * weight,
            0, 0};
}
double Planner::PathCurvature(const Car &car, double station, double span) const {
    auto a = Geometry(car, station - span), b = Geometry(car, station), c = Geometry(car, station + span);
    double ax = b.x - a.x, ay = b.y - a.y, bx = c.x - b.x, by = c.y - b.y;
    double denominator =
        std::max(0.001, std::hypot(ax, ay) * std::hypot(bx, by) * std::hypot(ax + bx, ay + by));
    return 2 * std::abs(ax * by - ay * bx) / denominator;
}
Car Planner::Switch(const Car &car, int line) const {
    Car next = car;
    next.target = line;
    next.switch_start = car.station;
    next.switch_length = std::max(60.0, car.speed * 2);
    if (car.replannable) {
        auto at = Geometry(car, car.station);
        auto before = Geometry(car, car.station - 1);
        auto after = Geometry(car, car.station + 1);
        next.source = car.target;
        next.switch_offset = {at.x - Sample(paths_, line, car.station, 2, 0),
                              at.y - Sample(paths_, line, car.station, 2, 1)};
        double speed_ratio = car.speed / settings_[ReferenceSpeed];
        double grip = settings_[LateralGrip] * (1 + settings_[Downforce] * speed_ratio * speed_ratio);
        double distance = std::hypot(next.switch_offset[0], next.switch_offset[1]);
        double duration = std::max(settings_[LineChangeSeconds], std::sqrt(5.77 * distance / (0.65 * grip)));
        next.switch_length = std::max(8.0, car.speed * duration);
        next.switch_slope = {
            (after.x - before.x - Sample(paths_, line, car.station + 1, 2, 0) +
             Sample(paths_, line, car.station - 1, 2, 0)) * 0.5,
            (after.y - before.y - Sample(paths_, line, car.station + 1, 2, 1) +
             Sample(paths_, line, car.station - 1, 2, 1)) * 0.5,
        };
    }
    return next;
}
double Planner::Lane(const Car &car, double station, double elapsed) const {
    if (car.replannable) {
        double lane = Sample(planned_offsets_, car.target, station);
        if (car.source != car.target) {
            auto correction = SwitchCorrection(car, station);
            auto normal = TrackNormal(station);
            lane += correction[0] * normal[0] + correction[1] * normal[1];
        }
        return lane + Residual(car, elapsed);
    }
    double weight = Blend(car, station);
    double lane = Sample(offsets_, car.source, station) * (1 - weight) +
                  Sample(offsets_, car.target, station) * weight + Residual(car, elapsed);
    const double forecast = car.passing_forecast ? 2.0 : MotionForecastSeconds;
    if (car.motion_forecast && elapsed < forecast) {
        double measured = car.observed_lane + car.observed_lane_rate * std::min(elapsed, 0.45);
        double lower = Sample(lane_bounds_, 0, station, 2, 0);
        double upper = Sample(lane_bounds_, 0, station, 2, 1);
        measured = std::clamp(measured, std::min(lower, car.observed_lane), std::max(upper, car.observed_lane));
        const double weight = car.passing_forecast ? Smooth((elapsed - 0.55) / 1.45)
                                                   : Smooth(elapsed / MotionForecastSeconds);
        lane += (1 - weight) * (measured - lane);
    }
    return lane;
}
Pose Planner::Position(const Car &car, double station, double elapsed, bool heading) const {
    if (car.replannable) {
        auto pose = Geometry(car, station);
        double residual = Residual(car, elapsed);
        if (residual != 0) {
            auto normal = TrackNormal(station);
            pose.x += normal[0] * residual;
            pose.y += normal[1] * residual;
        }
        if (heading) {
            auto before = Geometry(car, station - 2), after = Geometry(car, station + 2);
            pose.heading = std::atan2(after.y - before.y, after.x - before.x);
        }
        pose.lane = Lane(car, station, elapsed);
        return pose;
    }
    double w = Blend(car, station);
    double x = Sample(positions_, car.source, station, 2, 0) * (1 - w) +
               Sample(positions_, car.target, station, 2, 0) * w;
    double y = Sample(positions_, car.source, station, 2, 1) * (1 - w) +
               Sample(positions_, car.target, station, 2, 1) * w;
    double lane = Lane(car, station, elapsed);
    double residual = Residual(car, elapsed);
    const double forecast = car.passing_forecast ? 2.0 : MotionForecastSeconds;
    if (car.motion_forecast && elapsed < forecast) {
        residual = lane - (Sample(offsets_, car.source, station) * (1 - w) + Sample(offsets_, car.target, station) * w);
    }
    if (residual != 0) {
        auto normal = TrackNormal(station);
        x += normal[0] * residual;
        y += normal[1] * residual;
    }
    double angle = 0;
    if (heading) {
        auto coordinate = [&](double at, int axis) {
            double blend = Blend(car, at);
            return Sample(positions_, car.source, at, 2, axis) * (1 - blend) +
                   Sample(positions_, car.target, at, 2, axis) * blend;
        };
        double dx = coordinate(station + 2, 0) - coordinate(station - 2, 0);
        double dy = coordinate(station + 2, 1) - coordinate(station - 2, 1);
        angle = std::atan2(dy, dx);
    }
    return {x, y, angle, lane};
}
double Planner::Profile(const Car &car, double station, double pace) const {
    double speed = Sample(speeds_, car.source, station), weight = Blend(car, station);
    if (weight > 0) {
        double target = Sample(speeds_, car.target, station);
        speed = weight >= 1 ? target : std::min(speed, target);
    }
    if (car.source != car.target && weight > 0 && weight < 1) {
        double curve = PathCurvature(car, station, 4);
        double remainder = curve - settings_[LateralGrip] * settings_[Downforce] /
                                       (settings_[ReferenceSpeed] * settings_[ReferenceSpeed]);
        if (remainder > 0.00001) {
            speed = std::min(speed, std::sqrt(settings_[LateralGrip] / remainder) *
                                        Sample(node_scales_, 0, station));
        }
    }
    double target = std::min(speed, settings_[NormalCap + car.mode]);
    return pace * target;
}
double Planner::OpponentProfile(const Car &car, double station, double cap) const {
    double current = Sample(target_speeds_, car.target, station);
    double early = Sample(target_speeds_, car.target, station + OpponentBrakeLead);
    return std::min({cap, current, early});
}
double Planner::LeaderCap(const State &state, int index) const {
    if (state.count == 2) {
        bool leading = index == 0 ? state.order[1] > 0 : state.order[1] < 0;
        if (leading) {
            double fraction = std::clamp(state.lead_seconds / settings_[LeaderSpeedRamp], 0.0, 1.0);
            return settings_[BoostCap] + fraction * (settings_[NormalCap] - settings_[BoostCap]);
        }
    } else if (index > 0 && state.order[index] < 0) {
        return settings_[NormalCap];
    }
    return 200;
}

bool Planner::PaceLeader(const State &state) const {
    return state.count == 2 && state.order[1] > 0 && !state.pass_pending[1] &&
           Signed(state.cars[0].station, state.cars[1].station, settings_[LapLength]) >= -5;
}

int Planner::BrakeAction() const {
    return lines_ + static_cast<int>(LeaderPaces.size());
}
double Planner::Braking(double speed) const {
    double ratio = std::clamp(speed / settings_[ReferenceSpeed] / settings_[BrakeFullSpeed], 0.0, 1.0);
    double fade = ratio * ratio * (3 - 2 * ratio);
    return settings_[MaxBraking] * (settings_[BrakeLowScale] + (1 - settings_[BrakeLowScale]) *
                                                                   std::pow(fade, settings_[BrakeExponent]));
}
double Planner::Stopping(double speed) const {
    double coordinate = std::clamp(speed * 4, 0.0, 480.0);
    int first = std::min(479, static_cast<int>(coordinate));
    double weight = coordinate - first;
    return stopping_[first] * (1 - weight) + stopping_[first + 1] * weight;
}
double Planner::SafeSpeed(double available, double reaction) const {
    int lower = 0, upper = 480;
    while (upper - lower > 1) {
        int middle = (lower + upper) / 2;
        if (stopping_[middle] + reaction * middle * 0.25 <= available) {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    double a = stopping_[lower] + reaction * lower * 0.25, b = stopping_[upper] + reaction * upper * 0.25;
    return (lower + std::clamp((available - a) / std::max(0.001, b - a), 0.0, 1.0)) * 0.25;
}
double Planner::TrafficLimit(const State &state, int index,
                             const std::array<Pose, MaxCars> &positions) const {
    const auto &ego = state.cars[index];
    if (index == 0) {
        return 200;
    }
    double limit = 200;
    for (int i = 0; i < state.count; ++i) {
        if (i == index) {
            continue;
        }
        const auto &other = state.cars[i];
        double gap = Signed(other.station, ego.station, settings_[LapLength]);
        if (std::abs(gap) < 40) {
            const auto &own = positions[index];
            const auto &ahead = positions[i];
            double dx = ahead.x - own.x, dy = ahead.y - own.y;
            if (dx * dx + dy * dy < 900) {
                gap = dx * std::cos(own.heading) + dy * std::sin(own.heading);
            }
        }
        if (gap <= 0 || gap >= 120) {
            continue;
        }
        bool blocking = false;
        for (double ahead : {0.0, 0.5, 1.0}) {
            double at = ego.station + ego.speed * ahead;
            double own_lane = Lane(ego, at, state.elapsed + ahead);
            double other_lane = Lane(other, at, state.elapsed + ahead);
            blocking = blocking || std::abs(own_lane - other_lane) < 2.9;
        }
        if (!blocking) {
            continue;
        }
        double clearance = std::max(0.0, gap - BodyMargin);
        limit = std::min(limit, SafeSpeed(clearance + Stopping(other.speed), ReactionSeconds));
    }
    return limit;
}
bool Planner::Eligible(const State &state, int index) const {
    const auto &ego = state.cars[index];
    for (int i = 0; i < state.count; ++i) {
        if (i == index) {
            continue;
        }
        double gap = Signed(state.cars[i].station, ego.station, settings_[LapLength]);
        if (gap > 0 && gap <= BoostDistance) {
            return true;
        }
    }
    return false;
}
bool Planner::CanChange(const State &state, int index) const {
    const auto &ego = state.cars[index];
    if ((!ego.replannable && ego.source != ego.target) ||
        (index == 0 && state.elapsed == 0 && !state.can_switch)) {
        return false;
    }
    if (state.elapsed > 0) {
        auto actual = Position(ego, ego.station, state.elapsed);
        auto desired = Geometry(ego, ego.station);
        if (std::hypot(actual.x - desired.x, actual.y - desired.y) > (ego.replannable ? 2 : 1)) {
            return false;
        }
        auto before = Geometry(ego, ego.station - 4);
        auto after = Geometry(ego, ego.station + 4);
        double heading = std::atan2(after.y - before.y, after.x - before.x);
        if (std::abs(std::atan2(std::sin(actual.heading - heading), std::cos(actual.heading - heading))) >
            (ego.replannable ? 0.16 : 0.08)) {
            return false;
        }
    }
    return true;
}
bool Planner::LateralFeasible(const State &state, int line, int index) const {
    const auto &ego = state.cars[index];
    if (ego.replannable) {
        Car next = Switch(ego, line);
        double span = std::min(4.0, next.switch_length / 8);
        for (double fraction : {0.15, 0.35, 0.5, 0.65, 0.85}) {
            double at = ego.station + next.switch_length * fraction;
            double lane = Lane(next, at, 2);
            if (lane < Sample(lane_bounds_, 0, at, 2, 0) - 0.05 ||
                lane > Sample(lane_bounds_, 0, at, 2, 1) + 0.05) {
                return false;
            }
            double speed = std::min(ego.speed, Sample(target_speeds_, line, at));
            double speed_squared = speed * speed;
            double reference = settings_[ReferenceSpeed];
            double grip = settings_[LateralGrip] * (1 + settings_[Downforce] * speed_squared / (reference * reference));
            if (speed_squared * PathCurvature(next, at, span) > grip) {
                return false;
            }
        }
        return true;
    }
    double length = std::max(60.0, ego.speed * 2);
    double duration = length / std::max(8.0, ego.speed);
    for (double fraction : {0.0, 0.5, 1.0}) {
        double at = ego.station + length * fraction;
        double change = std::abs(Sample(offsets_, line, at) - Sample(offsets_, ego.source, at));
        double speed =
            std::min({ego.speed, Sample(target_speeds_, ego.source, at), Sample(target_speeds_, line, at)});
        double available =
            settings_[LateralGrip] * (1 + settings_[Downforce] * speed * speed /
                                              (settings_[ReferenceSpeed] * settings_[ReferenceSpeed]));
        double curve = std::max(Sample(curvature_, ego.source, at), Sample(curvature_, line, at));
        if (speed * speed * curve + 5.77 * change / (duration * duration) > available * 0.92) {
            return false;
        }
    }
    return true;
}
bool Planner::Feasible(const State &state, int line, int index) const {
    if (line == state.cars[index].target) {
        return true;
    }
    return CanChange(state, index) && LateralFeasible(state, line, index);
}
bool Planner::Contact(const Pose &a, const Pose &b) const {
    double dx = b.x - a.x, dy = b.y - a.y;
    if (dx * dx + dy * dy > 40) {
        return false;
    }
    double ax = std::cos(a.heading), ay = std::sin(a.heading), bx = std::cos(b.heading),
           by = std::sin(b.heading);
    const std::array<std::array<double, 2>, 4> axes{{{ax, ay}, {-ay, ax}, {bx, by}, {-by, bx}}};
    for (const auto &axis : axes) {
        double nx = axis[0], ny = axis[1];
        double extent = 2.50 * (std::abs(nx * ax + ny * ay) + std::abs(nx * bx + ny * by)) +
                        1.10 * (std::abs(-nx * ay + ny * ax) + std::abs(-nx * by + ny * bx));
        if (std::abs(dx * nx + dy * ny) >= extent) {
            return false;
        }
    }
    return true;
}
bool Planner::Equivalent(int first, int second, const State &state) const {
    double remaining =
        std::max(settings_[StepSeconds], HorizonSteps * settings_[StepSeconds] - state.elapsed);
    double length =
        std::max(100.0, std::min(std::max(settings_[BoostCap], state.cars[0].speed) * remaining,
                                 state.cars[0].speed * remaining +
                                     0.5 * settings_[EngineAcceleration] * remaining * remaining));
    for (int step = 0; step <= 12; ++step) {
        double station = state.cars[0].station + length * step / 12;
        if (std::abs(Sample(target_speeds_, first, station) - Sample(target_speeds_, second, station)) >
            0.02) {
            return false;
        }
        double dx = Sample(paths_, first, station, 2, 0) - Sample(paths_, second, station, 2, 0);
        double dy = Sample(paths_, first, station, 2, 1) - Sample(paths_, second, station, 2, 1);
        if (dx * dx + dy * dy > 0.0004) {
            return false;
        }
    }
    return true;
}
State Planner::Initial(const double *input, int count, const int *intents) const {
    if (count < 1 || count > MaxCars) {
        throw std::invalid_argument("Invalid car count");
    }
    State result;
    result.count = count;
    result.can_switch = input[10] > 0;
    result.brake_remaining = input[15];
    // For the ego row, columns 7 and 8 store pace and attack history.
    result.attack_until = input[0] + input[8];
    const double slowest = LeaderPaces.front();
    result.leader_pace = std::clamp(input[7], slowest, 1.0);
    result.pace_target = std::clamp(input[9], slowest, 1.0);
    for (int i = 0; i < count; ++i) {
        const double *row = input + StateWidth * i;
        auto &car = result.cars[i];
        car.station = row[0];
        car.speed = row[1];
        car.source = i == 0 ? static_cast<int>(row[3]) : intents[i];
        car.target = i == 0 ? static_cast<int>(row[4]) : intents[i];
        if (car.source < 0 || car.source >= lines_ || car.target < 0 || car.target >= lines_) {
            throw std::invalid_argument("Invalid trajectory ID");
        }
        car.switch_start = row[5];
        car.switch_length = row[6];
        car.lateral_speed = i == 0 ? 0 : row[7];
        car.acceleration = i == 0 ? 0 : row[10];
        car.replannable = i == 0;
        if (car.replannable) {
            car.switch_offset = {row[11], row[12]};
            car.switch_slope = {row[13], row[14]};
            car.observed_lane = row[2];
            car.observed_lane_rate = row[16];
        }
        car.motion_forecast = i > 0;
        if (car.motion_forecast) {
            car.observed_lane = row[2];
            car.observed_lane_rate = row[11];
        }
        car.motion = {row[18], row[19], row[20], row[21], row[22], row[23], std::hypot(row[20], row[21])};
        car.brake = row[24];
        car.residual = row[2] - Lane(car, car.station, 2);
        result.order[i] = static_cast<int>(row[8]);
        result.pass_pending[i] = i > 0 && (result.order[i] < 0 || row[9] > 0);
        if (i > 0) {
            result.clear_order[i] = static_cast<int>(row[StateWidth - 1]);
        }
    }
    if (count == 2) {
        // The opponent row has no observed trajectory ID in column 3.
        result.lead_seconds = std::clamp(input[StateWidth + 3], 0.0, settings_[LeaderSpeedRamp]);
    }
    for (int i = 1; i < count; ++i) {
        result.cars[i].mode = Eligible(result, i) ? 1 : 0;
    }
    result.maneuver = count == 2 && !PaceLeader(result) &&
        Signed(result.cars[1].station, result.cars[0].station, settings_[LapLength]) >= -6;
    if (count == 2) {
        result.following = input[17] > 0;
        if (Phase(result) == PassPhase::Clear && !PaceLeader(result)) {
            result.maneuver = true;
        }
    }
    if (result.maneuver) {
        result.cars[1].passing_forecast = true;
    }
    return result;
}
double Planner::SwitchProgressLoss(const Car &car, double acceleration, double drive) const {
    const double span = std::min(4.0, car.switch_length / 8);
    const double speed_squared = car.speed * car.speed;
    const double reference = settings_[ReferenceSpeed];
    const double lateral_grip = settings_[LateralGrip] * (1 + settings_[Downforce] * speed_squared /
                                                             (reference * reference));
    const double lateral = speed_squared * PathCurvature(car, car.station, span) / lateral_grip;
    Car original = car;
    original.target = original.source;
    const double original_lateral = speed_squared * PathCurvature(original, car.station, span) / lateral_grip;
    if (lateral <= original_lateral) {
        return 0;
    }

    const double longitudinal_grip = acceleration < 0 ? Braking(car.speed) : std::max(1.0, drive);
    const double longitudinal = acceleration / longitudinal_grip;
    // Estimate the lost distance from slowing enough to fit the combined grip demand.
    const double switch_demand = std::max(1.0, std::hypot(lateral, longitudinal));
    const double hold_demand = std::max(1.0, std::hypot(original_lateral, longitudinal));
    return car.speed * settings_[StepSeconds] *
           (1 / std::sqrt(hold_demand) - 1 / std::sqrt(switch_demand));
}
double Planner::Advance(State &state, int action, bool uncertain) const {
    if (state.terminal) {
        return 0;
    }
    auto &ego = state.cars[0];
    int target = action;
    state.following = state.maneuver && action == BrakeAction();
    if (state.following) {
        state.attack_until = ego.station;
    }
    if (action == BrakeAction()) {
        if (!state.maneuver) {
            state.brake_remaining = 0.35;
        }
        target = ego.target;
    } else if (action >= lines_ && action < BrakeAction()) {
        if (PaceLeader(state)) {
            state.pace_target = LeaderPaces[action - lines_];
        }
        target = PaceLeader(state) ? Continuation(state) : ego.target;
    }
    if (PaceLeader(state)) {
        const double step = 0.08 * settings_[StepSeconds];
        state.leader_pace += std::clamp(state.pace_target - state.leader_pace, -step, step);
    } else {
        state.pace_target = 1;
        state.leader_pace = std::min(1.0, state.leader_pace + 0.08 * settings_[StepSeconds]);
    }
    if (target < 0 || !Feasible(state, target)) {
        target = ego.target;
    }
    double reward = 0;
    if (target != ego.target) {
        double d = Sample(offsets_, target, ego.station) - Sample(offsets_, ego.source, ego.station);
        reward -= SwitchCost + 0.01 * d * d;
        ego = Switch(ego, target);
    }
    if (state.maneuver && !state.following && state.attack_until <= ego.station) {
        state.attack_until = ego.station + 3.2 * ego.speed;
    }
    ego.mode = 1;
    if (uncertain && state.elapsed >= 2) {
        double probability = 1 - std::exp(-settings_[OpponentSwitchRate] * settings_[StepSeconds]);
        for (int i = 1; i < state.count; ++i) {
            if (std::generate_canonical<double, 53>(random_) >= probability) {
                continue;
            }
            int line = static_cast<int>(random_() % lines_);
            auto &other = state.cars[i];
            if (line != other.target && Feasible(state, line, i)) {
                other.target = line;
                other.switch_start = other.station;
                other.switch_length = std::max(60.0, other.speed * 2);
            }
        }
    }
    State previous = state;
    const double ego_pace = previous.leader_pace;
    std::array<Pose, MaxCars> positions;
    for (int i = 0; i < state.count; ++i) {
        positions[i] = Position(state.cars[i], state.cars[i].station, state.elapsed);
    }
    for (int i = 0; i < state.count; ++i) {
        auto &car = state.cars[i];
        if (i > 0) {
            car.mode = Eligible(previous, i) ? 1 : 0;
        }
        double pace = i == 0 ? ego_pace : 1;
        double collision_limit = TrafficLimit(previous, i, positions);
        if (i == 0 && state.maneuver) {
            const auto &other = previous.cars[1];
            const double gap = Signed(other.station, car.station, settings_[LapLength]);
            if (gap > 0 && state.following) {
                collision_limit = std::min(collision_limit, other.speed + std::max(0.0, (gap - 9) * 0.65));
            }
        }
        double limit = std::min(collision_limit, LeaderCap(previous, i));
        const auto &actual = positions[i];
        // An opponent can deliberately drive away from its inferred line.
        if (i == 0) {
            auto desired = Geometry(car, car.station);
            double allowance = std::max(Sample(tracking_errors_, car.source, car.station),
                                        Sample(tracking_errors_, car.target, car.station));
            double excess = std::hypot(actual.x - desired.x, actual.y - desired.y) - allowance - 0.3;
            if (excess > 0) {
                limit = std::min(limit, std::max(10.0, Profile(car, car.station, pace) - 6 * excess));
            }
        }
        auto target = [&](double station) {
            double speed = Profile(car, station, pace);
            if (i > 0) {
                speed = std::min(speed, OpponentProfile(car, station, limit));
            }
            return std::min(speed, limit);
        };
        double wanted = target(car.station + car.speed * 0.08);
        double before = target(car.station - 5), after = target(car.station + 5);
        double blend = Blend(car, car.station);
        double factor = Sample(factors_, car.source, car.station) * (1 - blend) +
                        Sample(factors_, car.target, car.station) * blend;
        double planned = (after * after - before * before) / 20 * factor;
        double drive = settings_[EngineAcceleration] * 0.95,
               drag = settings_[RollingResistance] + settings_[Drag] * car.speed * car.speed;
        double acceleration = std::clamp(planned + settings_[SpeedGain] * (wanted - car.speed),
                                         -Braking(car.speed), std::max(0.0, drive - drag));
        if (i > 0 && state.elapsed < 1) {
            double weight = 1 - state.elapsed;
            double observed = std::min(car.acceleration, acceleration);
            acceleration += weight * (observed - acceleration);
            double brake = Braking(car.speed);
            double cap_acceleration = std::max(-brake, (limit - car.speed) / settings_[StepSeconds]);
            acceleration = std::clamp(acceleration, -brake, std::min(std::max(0.0, drive - drag), cap_acceleration));
        }
        if (i == 0 && previous.maneuver) {
            double brake = ManeuverBrake(previous, positions);
            if (previous.count == 2) {
                const auto &other = previous.cars[1];
                const double gap = Signed(other.station, car.station, settings_[LapLength]);
                const double other_accel = std::min(0.0, other.acceleration * std::max(0.0, 1 - state.elapsed));
                brake = std::max(brake, SweptBrake(gap, car.motion, other.motion, std::max(brake, car.brake),
                                                   other_accel));
            }
            if (brake > 0) {
                acceleration = std::min(acceleration, -brake * Braking(car.speed));
            }
        }
        if (i == 0 && state.brake_remaining > 1e-6) {
            acceleration = std::min(acceleration, -0.55 * Braking(car.speed));
        }
        if (car.speed - collision_limit > 0.5) {
            acceleration = std::min(acceleration,
                                    -Braking(car.speed) * std::min(1.0, (car.speed - collision_limit) / 2));
        }
        if (i == 0 && car.source != car.target) {
            const double lost = SwitchProgressLoss(car, acceleration, drive - drag);
            reward -= std::max(0.04, ProgressReward) * lost;
        }
        double updated = std::max(0.0, car.speed + acceleration * settings_[StepSeconds]);
        car.station += (car.speed + updated) * settings_[StepSeconds] * 0.5 * factor;
        car.speed = updated;
        if (state.maneuver) {
            const double dt = settings_[StepSeconds];
            const auto next = Position(car, car.station, state.elapsed + dt);
            const double heading_change = std::remainder(next.heading - actual.heading, 2 * std::acos(-1.0));
            car.motion = {next.x, next.y, (next.x - actual.x) / dt, (next.y - actual.y) / dt,
                          next.heading, heading_change / dt, updated};
            car.brake = std::clamp(-acceleration / Braking(updated), 0.0, 1.0);
        }
        if (car.source != car.target && car.station >= car.switch_start + car.switch_length) {
            car.source = car.target;
        }
    }
    state.elapsed += settings_[StepSeconds];
    state.brake_remaining = std::max(0.0, state.brake_remaining - settings_[StepSeconds]);
    reward += ProgressReward * (state.cars[0].station - previous.cars[0].station);
    auto pose = Position(state.cars[0], state.cars[0].station, state.elapsed);
    for (int i = 1; i < state.count; ++i) {
        auto opponent = Position(state.cars[i], state.cars[i].station, state.elapsed);
        if ((!state.cars[i].motion_forecast || state.elapsed <= ContactForecastSeconds + 1e-9) &&
            Contact(pose, opponent)) {
            state.terminal = true;
            return reward - CollisionPenalty;
        }
        double gap = Signed(state.cars[0].station, state.cars[i].station, settings_[LapLength]);
        double old_gap = Signed(previous.cars[0].station, previous.cars[i].station, settings_[LapLength]);
        if (state.maneuver) {
            double separation = std::abs(pose.lane - opponent.lane);
            if (state.elapsed > ContactForecastSeconds && std::abs(gap) < 6) {
                reward -= 0.35 * CollisionPenalty * settings_[StepSeconds] *
                          std::max(0.0, 1 - separation / SideBySideGap);
            }
            if (previous.order[i] < 0) {
                const double gained = std::clamp(gap, -14.0, 6.0) - std::clamp(old_gap, -14.0, 6.0);
                reward += 0.10 * std::min(gained, 0.0) + 0.10 * std::max(gained, 0.0) * OpenLane(separation);
            }
        }
        double clearance = settings_[PassClearance];
        int order = gap > 5 ? 1 : gap < -5 ? -1 : state.order[i];
        const int previous_leader = state.clear_order[i];
        if (previous_leader != 0 && std::abs(gap - old_gap) < settings_[LapLength] / 2) {
            const double progress = std::clamp(-previous_leader * gap, 0.0, clearance);
            const double old_progress = std::clamp(-previous_leader * old_gap, 0.0, clearance);
            reward += 0.25 * PassReward * (progress - old_progress) / clearance;
            if (old_progress < clearance && progress >= clearance) {
                reward += 0.75 * PassReward;
            }
        }
        if (std::abs(gap) >= clearance) {
            state.clear_order[i] = gap > 0 ? 1 : -1;
        }
        if (order < 0) {
            state.pass_pending[i] = true;
        } else if (gap >= clearance) {
            state.pass_pending[i] = false;
        }
        if (i == 1 && state.order[i] > 0) {
            double too_close = std::max(0.0, 20 - gap) / 20;
            const double excess_lead = std::max(0.0, gap - std::max(LeadGapTarget, clearance));
            reward -= (0.8 * too_close + LeadGapPenalty * excess_lead) * settings_[StepSeconds];
        }
        if (state.order[i] < 0) {
            double closed = std::clamp(-old_gap, 0.0, 100.0) - std::clamp(-gap, 0.0, 100.0);
            reward += ClosingReward * closed;
        }
        if (order < 0) {
            double at = state.cars[0].station;
            double separation = Lane(state.cars[0], at, state.elapsed) - Lane(state.cars[i], at, state.elapsed);
            double proximity = std::clamp(1 + gap / 45, 0.0, 1.0);
            reward += PassSetupReward * settings_[StepSeconds] * proximity * OpenLane(separation);
        }
        state.order[i] = order;
    }
    if (state.count == 2) {
        state.lead_seconds = state.order[1] == previous.order[1]
                                 ? std::min(settings_[LeaderSpeedRamp], previous.lead_seconds + settings_[StepSeconds])
                                 : 0;
    }
    return reward;
}
PassPhase Planner::Phase(const State &state) const {
    const auto &ego = state.cars[0];
    const double gap = Signed(state.cars[1].station, ego.station, settings_[LapLength]);
    const bool committed = state.attack_until > ego.station;
    if (std::abs(gap) <= 8) {
        return PassPhase::Alongside;
    } else if (committed) {
        return gap > 0 ? PassPhase::Approach : PassPhase::Clear;
    } else {
        return state.following ? PassPhase::Abort : PassPhase::Ready;
    }
}

double Planner::ManeuverBrake(const State &state, const std::array<Pose, MaxCars> &poses) const {
    const auto &ego = state.cars[0], &other = state.cars[1];
    const double gap = Signed(other.station, ego.station, settings_[LapLength]);
    const double closing = std::max(0.0, ego.speed - other.speed);
    const double braking = std::min(0.0, other.acceleration * std::max(0.0, 1 - state.elapsed));
    const double preview = TrafficPreview(gap, closing, braking);
    if (preview < 0) {
        return 0;
    }
    const double separation = poses[1].lane - poses[0].lane;
    const double displacement = Lane(ego, ego.station + ego.speed * preview, state.elapsed) -
                                poses[0].lane;
    const double drift = other.observed_lane_rate * std::min(0.35, preview);
    const double predicted = separation + drift - displacement * std::min(1.0, preview / 0.35);
    return TrafficBrake(gap, closing, braking, preview, separation, predicted);
}

void Planner::ManeuverActions(const State &state, Node &node) const {
    const auto &ego = state.cars[0], &other = state.cars[1];
    const double gap = Signed(other.station, ego.station, settings_[LapLength]);
    const int keep = ego.target;
    const auto phase = Phase(state);
    const bool holding_side = phase == PassPhase::Approach || phase == PassPhase::Alongside ||
                              phase == PassPhase::Clear;
    if (holding_side || !CanChange(state, 0)) {
        node.actions.push_back(keep);
        const double closing = std::max(0.0, ego.speed - other.speed);
        const double separation = Lane(ego, ego.station, state.elapsed) -
                                  Lane(other, other.station, state.elapsed);
        const double room = gap - 5.8;
        if (gap > 0 && (state.attack_until <= ego.station ||
                        (std::abs(separation) < SideBySideGap && room < 0.75 * closing))) {
            node.actions.push_back(BrakeAction());
        }
        return;
    }
    node.actions.push_back(BrakeAction());

    const double closing = std::max(2.0, ego.speed - other.speed);
    const double brake = std::clamp(other.acceleration, -12.0, 0.0);
    const double t = std::clamp(2 * std::max(0.0, gap) /
        (closing + std::sqrt(closing * closing - 2 * brake * std::max(0.0, gap))), 0.4, 2.2);
    std::array<double, 2> best{-1e9, -1e9};
    std::array<int, 2> passing{-1, -1};
    for (int line = 0; line < lines_; ++line) {
        if (!Feasible(state, line)) {
            continue;
        }
        const auto path = line == ego.target ? ego : Switch(ego, line);
        double room = 1e9, speed = 0;
        int side = 0;
        for (double offset : {-0.25, 0.0, 0.45, 0.9}) {
            const double time = t + offset;
            const double at = ego.station + time *
                std::min(ego.speed, Sample(target_speeds_, line, ego.station + ego.speed * time));
            const double other_at = other.station + other.speed * time;
            const double lane = state.elapsed > 0 ? Lane(other, other_at, state.elapsed + time) :
                other.observed_lane + other.observed_lane_rate * std::min(time, 0.45);
            const double separation = Lane(path, at, state.elapsed + time) - lane;
            if (side == 0) {
                side = separation < 0 ? -1 : 1;
            }
            room = std::min(room, separation * side);
            speed += Sample(target_speeds_, line, at);
        }
        const double alongside = ego.observed_lane - other.observed_lane;
        const bool holds_open_side = state.elapsed == 0 && line == ego.target &&
            side * alongside >= 2.2 && room >= 1.5;
        const double score = 0.25 * speed + 2 * std::min(room, 4.0) + (holds_open_side ? 5 : 0);
        const int index = side > 0;
        if ((room >= 2.2 || holds_open_side) && score > best[index]) {
            best[index] = score;
            passing[index] = line;
        }
    }
    const double separation = ego.observed_lane - other.observed_lane;
    if (state.elapsed == 0 && std::abs(separation) >= 2.2) {
        const int side = separation > 0;
        if (passing[1 - side] == keep) {
            passing[1 - side] = -1;
        }
        if (passing[side] < 0) {
            passing[side] = keep;
        }
    }
    for (int action : passing) {
        if (action >= 0) {
            node.actions.push_back(action);
        }
    }
    if (node.actions.size() == 1) {
        node.actions.push_back(keep);
    }
}

void Planner::Actions(const State &state, Node &node, bool root) {
    if (state.maneuver && !PaceLeader(state)) {
        ManeuverActions(state, node);
        return;
    }
    if (PaceLeader(state)) {
        node.actions.push_back(Continuation(state));
        const int first = lines_, last = BrakeAction() - 1;
        node.actions.push_back(first);
        if (last - first >= 5) {
            // Progressive widening must see the slowest, fastest, and intermediate paces early.
            node.actions.push_back(last);
            for (int divisions = 2; divisions < 2 * (last - first); divisions *= 2) {
                for (int part = 1; part < divisions; part += 2) {
                    const int action = first + (last - first) * part / divisions;
                    if (std::find(node.actions.begin(), node.actions.end(), action) == node.actions.end()) {
                        node.actions.push_back(action);
                    }
                }
            }
        } else {
            for (int action = first + 1; action <= last; ++action) {
                node.actions.push_back(action);
            }
        }
        return;
    }
    const int cap = Eligible(state, 0) ? BoostCap : NormalCap;
    std::vector<std::pair<double, int>> ranked;
    const auto &car = state.cars[0];
    bool can_change = CanChange(state, 0);
    double pace = state.leader_pace;
    const int speed_samples = 3;
    const double spacing = 80;
    for (int line = 0; line < lines_; ++line) {
        if (line != car.target && (!can_change || !LateralFeasible(state, line, 0))) {
            continue;
        }
        if (line != car.target && line != 0 && Equivalent(line, car.target, state)) {
            continue;
        }
        double speed = 0;
        for (int step = 0; step < speed_samples; ++step) {
            double target =
                std::min(Sample(speeds_, line, car.station + step * spacing), settings_[cap]);
            speed += target;
        }
        double change =
            std::abs(Sample(offsets_, line, car.station) - Sample(offsets_, car.target, car.station));
        double score = pace * speed / speed_samples - 0.2 * change - 0.15 * (native_laps_[line] - native_laps_[0]);
        ranked.emplace_back(score, line);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<int> result;
    auto add = [&](int action) {
        if (std::find(result.begin(), result.end(), action) == result.end()) {
            result.push_back(action);
        }
    };
    if (root && can_change && state.count == 2 && state.cars[1].motion_forecast) {
        const auto &other = state.cars[1];
        double gap = Signed(other.station, car.station, settings_[LapLength]);
        double closing = car.speed - other.speed;
        double braking = std::clamp(other.acceleration, -10.0, 0.0);
        if (std::abs(gap) < 45) {
            std::array<double, 7> overlap{};
            int count = 0;
            for (double time : {0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4}) {
                double ahead = gap - closing * time + 0.5 * braking * time * time;
                if (std::abs(ahead) <= BodyMargin) {
                    overlap[count++] = time;
                }
            }
            auto clear_at_overlap = [&](int line) {
                auto path = line == car.target ? car : Switch(car, line);
                int side = 0;
                for (int i = 0; i < count; ++i) {
                    double time = overlap[i];
                    double own_station = car.station + car.speed * time;
                    double other_station = other.station + other.speed * time + 0.5 * braking * time * time;
                    double measured = other.observed_lane + other.observed_lane_rate * std::min(time, 0.45);
                    measured = std::clamp(measured, Sample(lane_bounds_, 0, other_station, 2, 0),
                                          Sample(lane_bounds_, 0, other_station, 2, 1));
                    double separation = Lane(path, own_station, time) - measured;
                    int next_side = separation <= -SideBySideGap ? -1 : separation >= SideBySideGap ? 1 : 0;
                    if (next_side == 0 || (side != 0 && side != next_side)) {
                        return false;
                    }
                    side = next_side;
                }
                return true;
            };
            if (count > 0 && !clear_at_overlap(car.target)) {
                // Keep actions open on both sides until the measured approach rules one out.
                for (const auto &entry : ranked) {
                    if (clear_at_overlap(entry.second)) {
                        node.actions.push_back(entry.second);
                    }
                }
                if (!node.actions.empty()) {
                    return;
                }
            }
        }
    }
    add(car.target);
    for (int i = 1; i < state.count; ++i) {
        const auto &other = state.cars[i];
        double gap = Signed(other.station, car.station, settings_[LapLength]);
        if (gap < -5.8 || gap > 35) {
            continue;
        }
        double deceleration = std::min(0.0, other.acceleration);
        for (double time : {0.0, 0.25, 0.5, 0.75}) {
            double closing = car.speed - other.speed - deceleration * time;
            double ahead = gap - (car.speed - other.speed) * time + 0.5 * deceleration * time * time;
            if (ahead < -5.8 || ahead > BodyMargin + std::max(0.0, closing) * 0.2) {
                continue;
            }
            double own_station = car.station + car.speed * time;
            double other_station = other.station + other.speed * time + 0.5 * deceleration * time * time;
            double separation = Lane(car, own_station, state.elapsed + time) -
                                Lane(other, other_station, state.elapsed + time);
            if (std::abs(separation) < SideBySideGap + 0.5) {
                add(BrakeAction());
                break;
            }
        }
    }
    if (std::any_of(ranked.begin(), ranked.end(), [](const auto &entry) { return entry.second == 0; })) {
        add(0);
    }
    if (root && state.count == 2 && can_change) {
        const auto &other = state.cars[1];
        double gap = Signed(other.station, car.station, settings_[LapLength]);
        if (gap > 0 && gap < 45) {
            std::array<double, 2> best{};
            std::array<int, 2> passing{-1, -1};
            for (const auto &entry : ranked) {
                int line = entry.second;
                auto path = line == car.target ? car : Switch(car, line);
                std::array<double, 2> room{}, narrowest{1, 1};
                for (double time : {0.6, 1.2, 1.8, 2.4}) {
                    double station = car.station + car.speed * time;
                    double separation = Lane(path, station, state.elapsed + time) -
                                        Lane(other, station, state.elapsed + time);
                    int side = separation > 0 ? 1 : 0;
                    double space = std::clamp(std::abs(separation) - 2.2, 0.0, 5.0);
                    room[side] += space;
                    narrowest[side] = std::min(narrowest[side], space);
                    narrowest[1 - side] = 0;
                }
                for (int side = 0; side < 2; ++side) {
                    double score = room[side] + 3 * narrowest[side];
                    if (score > best[side]) {
                        best[side] = score;
                        passing[side] = entry.second;
                    }
                }
            }
            for (int action : passing) {
                if (action >= 0) {
                    add(action);
                }
            }
        }
    }
    std::vector<int> similar;
    std::vector<std::array<double, 6>> sampled_paths;
    double distance = std::max(160.0, car.speed * settings_[StepSeconds] * HorizonSteps * 0.6);
    auto sample_path = [&](int line) {
        std::array<double, 6> path;
        for (std::size_t i = 0; i < path.size(); ++i) {
            double at = car.station + distance * (i + 1) / path.size();
            path[i] = Sample(offsets_, line, at);
        }
        return path;
    };
    if (root) {
        sampled_paths.push_back(sample_path(car.target));
        if (car.target != 0 && std::find(result.begin(), result.end(), 0) != result.end()) {
            sampled_paths.push_back(sample_path(0));
        }
    }
    for (const auto &[score, action] : ranked) {
        if (std::find(result.begin(), result.end(), action) != result.end()) {
            continue;
        }
        if (root) {
            auto path = sample_path(action);
            bool duplicate = std::any_of(sampled_paths.begin(), sampled_paths.end(), [&](const auto &other) {
                for (std::size_t i = 0; i < path.size(); ++i) {
                    if (std::abs(path[i] - other[i]) >= 1) {
                        return false;
                    }
                }
                return true;
            });
            if (duplicate) {
                similar.push_back(action);
                continue;
            }
            sampled_paths.push_back(path);
        }
        result.push_back(action);
    }
    // Widen into different paths first, then revisit nearby variants if time allows.
    result.insert(result.end(), similar.begin(), similar.end());
    node.actions = std::move(result);
}
std::uint64_t Planner::Observation(const State &state) const {
    std::uint64_t hash = 1469598103934665603ULL;
    for (int i = 0; i < state.count; ++i) {
        auto pose = Position(state.cars[i], state.cars[i].station, state.elapsed, false);
        for (double coordinate : {pose.x, pose.y}) {
            hash ^= static_cast<std::uint64_t>(std::llround(coordinate / 1.5));
            hash *= 1099511628211ULL;
        }
    }
    if (state.maneuver) {
        hash ^= static_cast<std::uint64_t>(Phase(state));
        hash *= 1099511628211ULL;
    }
    return hash;
}
int Planner::Continuation(const State &state) const {
    const auto &ego = state.cars[0];
    if (ego.source != ego.target) {
        return ego.target;
    }
    if (ego.target != 0) {
        double merge_seconds = std::max(60.0, ego.speed * 2) / std::max(8.0, ego.speed);
        for (int i = 1; i < state.count; ++i) {
            const auto &other = state.cars[i];
            double gap = Signed(other.station, ego.station, settings_[LapLength]);
            double clearance = BodyMargin + std::max(0.0, other.speed - ego.speed) *
                                                           (merge_seconds + ReactionSeconds);
            double reference_lane = Sample(offsets_, 0, other.station);
            double other_lane = Lane(other, other.station, state.elapsed);
            if (gap > -clearance && gap < 120 && std::abs(reference_lane - other_lane) < 2.9) {
                return ego.target;
            }
        }
    }
    return Feasible(state, 0) ? 0 : ego.target;
}
double Planner::DecisionDuration(const State &state) const {
    int horizon = HorizonSteps;
    if (state.maneuver) {
        horizon = std::min(horizon, static_cast<int>(std::ceil(3.2 / settings_[StepSeconds])));
    }
    int remaining = horizon - static_cast<int>(std::llround(state.elapsed / settings_[StepSeconds]));
    int count = state.elapsed == 0 ? 1 : TailSteps;
    return std::max(0, std::min(count, remaining)) * settings_[StepSeconds];
}
double Planner::PlanStep(State &state, int action) const {
    int steps = static_cast<int>(std::llround(DecisionDuration(state) / settings_[StepSeconds]));
    double value = 0, discount = 1;
    for (int step = 0; step < steps && !state.terminal; ++step) {
        value += discount * Advance(state, action);
        discount *= std::exp(-settings_[StepSeconds] / DiscountSeconds);
    }
    return value;
}
double Planner::Rollout(State state) const {
    double total = 0, discount = 1;
    while (!state.terminal && DecisionDuration(state) > 0) {
        double duration = DecisionDuration(state);
        int action = state.following ? BrakeAction() : state.cars[0].target;
        total += discount * PlanStep(state, action);
        discount *= std::exp(-duration / DiscountSeconds);
    }
    return total;
}
double Planner::Simulate(State state, int node) {
    if (DecisionDuration(state) <= 0 || state.terminal) {
        return 0;
    }
    if (nodes_[node].actions.empty()) {
        Actions(state, nodes_[node], node == 0);
    }
    int width = std::min(static_cast<int>(nodes_[node].actions.size()),
                         std::max(2, static_cast<int>(std::ceil(2 * std::sqrt(nodes_[node].visits + 1)))));
    int selected = nodes_[node].actions[0];
    double best = -std::numeric_limits<double>::infinity();
    for (int index = 0; index < width; ++index) {
        int action = nodes_[node].actions[index], visits = nodes_[node].counts[action];
        double score = visits == 0 ? 1e12 - index
                                   : nodes_[node].sums[action] / visits +
                                         Exploration *
                                             std::sqrt(std::log(nodes_[node].visits + 1.0) / visits);
        if (score > best) {
            best = score;
            selected = action;
        }
    }
    double duration = DecisionDuration(state);
    double value = PlanStep(state, selected);
    if (!state.terminal && DecisionDuration(state) > 0) {
        Edge key{node, selected, Observation(state)};
        auto found = children_.find(key);
        double future;
        if (found == children_.end()) {
            int child = static_cast<int>(nodes_.size());
            nodes_.emplace_back();
            children_.emplace(key, child);
            future = Rollout(state);
        } else {
            future = Simulate(state, found->second);
        }
        value += std::exp(-duration / DiscountSeconds) * future;
    }
    nodes_[node].visits += 1;
    nodes_[node].counts[selected] += 1;
    nodes_[node].sums[selected] += value;
    return value;
}
void Planner::Search(const double *input, int count, const double *beliefs, std::uint64_t seed,
                     double *output) {
    auto began = std::chrono::steady_clock::now();
    random_.seed(seed);
    nodes_.clear();
    children_.clear();
    nodes_.emplace_back();
    std::array<int, MaxCars> intents{};
    double budget = settings_[BudgetMilliseconds];
    for (int car = 1; car < count; ++car) {
        const double *row = beliefs + (car - 1) * lines_;
        intents[car] = static_cast<int>(std::max_element(row, row + lines_) - row);
    }
    Actions(Initial(input, count, intents.data()), nodes_[0], true);
    for (int iteration = 0; iteration < IterationLimit; ++iteration) {
        for (int car = 1; car < count; ++car) {
            std::discrete_distribution<int> distribution(beliefs + (car - 1) * lines_,
                                                         beliefs + car * lines_);
            intents[car] = distribution(random_);
        }
        State initial = Initial(input, count, intents.data());
        Simulate(initial, 0);
        if (nodes_[0].actions.size() == 1) {
            break;
        }
        double milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        if (budget > 0 && milliseconds >= budget) {
            break;
        }
    }
    const auto &root = nodes_[0];
    int selected = root.actions.front();
    for (int action : root.actions) {
        double margin = selected == root.actions.front() && action != BrakeAction() ? 0.12 : 0;
        if (root.counts[action] > 0 &&
            root.sums[action] / root.counts[action] > root.sums[selected] / root.counts[selected] + margin) {
            selected = action;
        }
    }
    State initial = Initial(input, count, intents.data());
    output[0] = selected;
    output[1] = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    output[2] = initial.maneuver && selected < lines_ && initial.attack_until <= initial.cars[0].station
        ? 3.2 * initial.cars[0].speed : 0;
}
bool Planner::PredictContact(const double *input, int count, const int *intents, int line, int steps) const {
    State state = Initial(input, count, intents);
    for (int step = 0; step < steps && !state.terminal; ++step) {
        Advance(state, line, false);
    }
    return state.terminal;
}
int Planner::Continue(const double *input, int count, const int *intents) const {
    return Continuation(Initial(input, count, intents));
}
} // namespace racing_mcts
namespace {
thread_local std::string error;
}
extern "C" {
int mcts_abi_version() {
    return 43;
}
double mcts_traffic_preview(double gap, double closing, double braking) {
    return racing_mcts::TrafficPreview(gap, closing, braking);
}
double mcts_traffic_brake(double gap, double closing, double braking, double preview, double separation,
                          double predicted) {
    return racing_mcts::TrafficBrake(gap, closing, braking, preview, separation, predicted);
}
double mcts_swept_brake(double gap, const double *ego, const double *opponent,
                         double ego_brake, double opponent_acceleration) {
    const racing_mcts::TrafficMotion own_motion{ego[0], ego[1], ego[2], ego[3], ego[4], ego[5], ego[6]};
    const racing_mcts::TrafficMotion opponent_motion{
        opponent[0], opponent[1], opponent[2], opponent[3], opponent[4], opponent[5], opponent[6]};
    return racing_mcts::SweptBrake(gap, own_motion, opponent_motion, ego_brake, opponent_acceleration);
}
void *mcts_create(const double *settings, int setting_count, const double *paths, const double *target_speeds,
                  const double *positions, const double *offsets, const double *speeds, const double *factors,
                  const double *curvature, const double *centre, const double *node_scales,
                  const double *native_laps, const double *tracking_errors, const double *planned_offsets,
                  const double *lane_bounds) {
    try {
        if (setting_count != racing_mcts::SettingCount) {
            throw std::invalid_argument("Invalid MCTS settings array length");
        }
        return new racing_mcts::Planner(settings, paths, target_speeds, positions, offsets, speeds, factors,
                                        curvature, centre, node_scales, native_laps, tracking_errors, planned_offsets, lane_bounds);
    } catch (const std::exception &exception) {
        error = exception.what();
        return nullptr;
    }
}
void mcts_destroy(void *planner) {
    delete static_cast<racing_mcts::Planner *>(planner);
}
int mcts_continue(void *planner, const double *input, int count, const int *intents) {
    try {
        return static_cast<racing_mcts::Planner *>(planner)->Continue(input, count, intents);
    } catch (const std::exception &exception) {
        error = exception.what();
        return -1;
    }
}
int mcts_search(void *planner, const double *input, int count, const double *beliefs, std::uint64_t seed,
                double *output) {
    try {
        static_cast<racing_mcts::Planner *>(planner)->Search(input, count, beliefs, seed, output);
        return 1;
    } catch (const std::exception &exception) {
        error = exception.what();
        return 0;
    }
}
int mcts_predict_contact(void *planner, const double *input, int count, const int *intents, int line, int steps) {
    try {
        return static_cast<racing_mcts::Planner *>(planner)->PredictContact(input, count, intents, line, steps);
    } catch (const std::exception &exception) {
        error = exception.what();
        return -1;
    }
}
const char *mcts_error() {
    return error.c_str();
}
}
