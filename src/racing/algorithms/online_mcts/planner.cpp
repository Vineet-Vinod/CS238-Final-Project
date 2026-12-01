#include "planner.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace racing_mcts {
namespace {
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
                 const double *native_laps, const double *tracking_errors)
    : paths_(paths), target_speeds_(target_speeds), positions_(positions), offsets_(offsets), speeds_(speeds),
      factors_(factors), curvature_(curvature), centre_(centre), node_scales_(node_scales),
      native_laps_(native_laps), tracking_errors_(tracking_errors),
      lines_(static_cast<int>(settings[LineCount])), samples_(static_cast<int>(settings[SampleCount])) {
    std::copy_n(settings, settings_.size(), settings_.begin());
    if (lines_ < 1 || lines_ > MaxLines || samples_ < 64 || settings_[StepSeconds] <= 0 ||
        settings_[HorizonSteps] < 1) {
        throw std::invalid_argument("Invalid MCTS model dimensions");
    }
    nodes_.reserve(static_cast<std::size_t>(settings_[IterationLimit]) + 1);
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
Pose Planner::Geometry(const Car &car, double station) const {
    double weight = Blend(car, station);
    return {Sample(paths_, car.source, station, 2, 0) * (1 - weight) +
                Sample(paths_, car.target, station, 2, 0) * weight,
            Sample(paths_, car.source, station, 2, 1) * (1 - weight) +
                Sample(paths_, car.target, station, 2, 1) * weight,
            0, 0};
}
Pose Planner::Position(const Car &car, double station, double elapsed) const {
    double w = Blend(car, station);
    double x = Sample(positions_, car.source, station, 2, 0) * (1 - w) +
               Sample(positions_, car.target, station, 2, 0) * w;
    double y = Sample(positions_, car.source, station, 2, 1) * (1 - w) +
               Sample(positions_, car.target, station, 2, 1) * w;
    double tx = Sample(centre_, 0, station + 2, 2, 0) - Sample(centre_, 0, station - 2, 2, 0);
    double ty = Sample(centre_, 0, station + 2, 2, 1) - Sample(centre_, 0, station - 2, 2, 1);
    double length = std::max(0.001, std::hypot(tx, ty)), residual = Residual(car, elapsed);
    double lane = Sample(offsets_, car.source, station) * (1 - w) +
                  Sample(offsets_, car.target, station) * w + residual;
    auto coordinate = [&](double at, int axis) {
        double blend = Blend(car, at);
        return Sample(positions_, car.source, at, 2, axis) * (1 - blend) +
               Sample(positions_, car.target, at, 2, axis) * blend;
    };
    double dx = coordinate(station + 2, 0) - coordinate(station - 2, 0);
    double dy = coordinate(station + 2, 1) - coordinate(station - 2, 1);
    return {x - ty / length * residual, y + tx / length * residual, std::atan2(dy, dx), lane};
}
double Planner::Profile(const Car &car, double station) const {
    double speed = Sample(speeds_, car.source, station), weight = Blend(car, station);
    if (weight > 0) {
        double target = Sample(speeds_, car.target, station);
        speed = weight >= 1 ? target : std::min(speed, target);
    }
    if (car.source != car.target && weight > 0 && weight < 1) {
        auto a = Geometry(car, station - 4), b = Geometry(car, station), c = Geometry(car, station + 4);
        double ax = b.x - a.x, ay = b.y - a.y, bx = c.x - b.x, by = c.y - b.y;
        double denominator =
            std::max(0.001, std::hypot(ax, ay) * std::hypot(bx, by) * std::hypot(ax + bx, ay + by));
        double curve = 2 * std::abs(ax * by - ay * bx) / denominator;
        double remainder = curve - settings_[LateralGrip] * settings_[Downforce] /
                                       (settings_[ReferenceSpeed] * settings_[ReferenceSpeed]);
        if (remainder > 0.00001) {
            speed = std::min(speed, std::sqrt(settings_[LateralGrip] / remainder) *
                                        Sample(node_scales_, 0, station));
        }
    }
    double target = std::min(speed, settings_[NormalCap + car.mode]);
    return car.mode == 0 ? std::max(0.0, target - settings_[NormalSpeedPenalty]) : target;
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
double Planner::TrafficLimit(const State &state, int index) const {
    const auto &ego = state.cars[index];
    double limit = 200;
    for (int i = 0; i < state.count; ++i) {
        if (i == index) {
            continue;
        }
        const auto &other = state.cars[i];
        double gap = Signed(other.station, ego.station, settings_[LapLength]);
        if (std::abs(gap) < 40) {
            auto own = Position(ego, ego.station, state.elapsed);
            auto ahead = Position(other, other.station, state.elapsed);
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
            double own_lane = Position(ego, at, state.elapsed + ahead).lane;
            double other_lane = Position(other, at, state.elapsed + ahead).lane;
            blocking = blocking || std::abs(own_lane - other_lane) < 2.9;
        }
        if (!blocking) {
            continue;
        }
        double clearance = std::max(0.0, gap - settings_[BodyMargin]);
        limit = std::min(limit, SafeSpeed(clearance + Stopping(other.speed), settings_[ReactionSeconds]));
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
        if (gap > 0 && gap <= settings_[BoostDistance]) {
            return true;
        }
    }
    return false;
}
bool Planner::CanChange(const State &state, int index) const {
    const auto &ego = state.cars[index];
    if (ego.source != ego.target || (index == 0 && state.elapsed == 0 && !state.can_switch)) {
        return false;
    }
    if (state.elapsed > 0) {
        auto actual = Position(ego, ego.station, state.elapsed);
        auto desired = Geometry(ego, ego.station);
        if (std::hypot(actual.x - desired.x, actual.y - desired.y) > 1) {
            return false;
        }
        auto before = Geometry(ego, ego.station - 4);
        auto after = Geometry(ego, ego.station + 4);
        double heading = std::atan2(after.y - before.y, after.x - before.x);
        if (std::abs(std::atan2(std::sin(actual.heading - heading), std::cos(actual.heading - heading))) >
            0.08) {
            return false;
        }
    }
    return true;
}
bool Planner::LateralFeasible(const State &state, int line, int index) const {
    const auto &ego = state.cars[index];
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
        std::max(settings_[StepSeconds], settings_[HorizonSteps] * settings_[StepSeconds] - state.elapsed);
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
        car.lateral_speed = row[7];
        car.residual = row[2] - Position(car, car.station, 2).lane;
        result.order[i] = static_cast<int>(row[8]);
        car.mode = i == 0 ? static_cast<int>(row[9]) : 0;
    }
    for (int i = 1; i < count; ++i) {
        result.cars[i].mode = Eligible(result, i) ? 1 : 0;
    }
    return result;
}
double Planner::Advance(State &state, int action, bool uncertain) const {
    if (state.terminal) {
        return 0;
    }
    auto &ego = state.cars[0];
    int target = action % lines_, mode = Eligible(state, 0) ? 1 : 0;
    if (target < 0 || !Feasible(state, target)) {
        target = ego.target;
    }
    double reward = 0;
    if (target != ego.target) {
        double d = Sample(offsets_, target, ego.station) - Sample(offsets_, ego.source, ego.station);
        reward -= settings_[SwitchCost] + 0.01 * d * d;
        ego.target = target;
        ego.switch_start = ego.station;
        ego.switch_length = std::max(60.0, ego.speed * 2);
    }
    ego.mode = mode;
    if (uncertain && state.elapsed >= 2 && settings_[OpponentSwitchRate] > 0) {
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
    for (int i = 0; i < state.count; ++i) {
        auto &car = state.cars[i];
        if (i > 0) {
            car.mode = Eligible(previous, i) ? 1 : 0;
        }
        double collision_limit = TrafficLimit(previous, i);
        double limit = collision_limit;
        auto actual = Position(car, car.station, state.elapsed);
        auto desired = Geometry(car, car.station);
        double allowance = std::max(Sample(tracking_errors_, car.source, car.station),
                                    Sample(tracking_errors_, car.target, car.station));
        double excess = std::hypot(actual.x - desired.x, actual.y - desired.y) - allowance - 0.3;
        if (excess > 0) {
            limit = std::min(limit, std::max(10.0, Profile(car, car.station) - 6 * excess));
        }
        double wanted = std::min(Profile(car, car.station + car.speed * 0.08), limit);
        double before = std::min(Profile(car, car.station - 5), limit),
               after = std::min(Profile(car, car.station + 5), limit);
        double blend = Blend(car, car.station);
        double factor = Sample(factors_, car.source, car.station) * (1 - blend) +
                        Sample(factors_, car.target, car.station) * blend;
        double planned = (after * after - before * before) / 20 * factor;
        double drive = settings_[EngineAcceleration] * 0.95,
               drag = settings_[RollingResistance] + settings_[Drag] * car.speed * car.speed;
        double acceleration = std::clamp(planned + settings_[SpeedGain] * (wanted - car.speed),
                                         -Braking(car.speed), std::max(0.0, drive - drag));
        if (car.speed - collision_limit > 0.5) {
            acceleration = std::min(acceleration,
                                    -Braking(car.speed) * std::min(1.0, (car.speed - collision_limit) / 2));
        }
        double updated = std::max(0.0, car.speed + acceleration * settings_[StepSeconds]);
        car.station += (car.speed + updated) * settings_[StepSeconds] * 0.5 * factor;
        car.speed = updated;
        if (car.source != car.target && car.station >= car.switch_start + car.switch_length) {
            car.source = car.target;
        }
    }
    state.elapsed += settings_[StepSeconds];
    reward += settings_[ProgressReward] * (state.cars[0].station - previous.cars[0].station);
    auto pose = Position(state.cars[0], state.cars[0].station, state.elapsed);
    for (int i = 1; i < state.count; ++i) {
        if (Contact(pose, Position(state.cars[i], state.cars[i].station, state.elapsed))) {
            state.terminal = true;
            return reward - settings_[CollisionPenalty];
        }
        double gap = Signed(state.cars[0].station, state.cars[i].station, settings_[LapLength]);
        int order = gap > 5 ? 1 : gap < -5 ? -1 : state.order[i];
        if (order != state.order[i] && state.order[i] != 0) {
            reward += order > 0 ? settings_[PassReward] : -settings_[PassReward] * settings_[LossPenalty];
        }
        state.order[i] = order;
    }
    return reward;
}
std::vector<int> Planner::Actions(const State &state) {
    bool boost = Eligible(state, 0);
    std::vector<std::pair<double, int>> ranked;
    const auto &car = state.cars[0];
    bool can_change = CanChange(state, 0);
    for (int line = 0; line < lines_; ++line) {
        if (line != car.target && (!can_change || !LateralFeasible(state, line, 0))) {
            continue;
        }
        if (line != car.target && line != 0 && Equivalent(line, car.target, state)) {
            continue;
        }
        int mode = static_cast<int>(boost);
        double speed = 0;
        for (int step = 0; step < 3; ++step) {
            double target =
                std::min(Sample(speeds_, line, car.station + step * 80), settings_[NormalCap + mode]);
            speed += mode == 0 ? std::max(0.0, target - settings_[NormalSpeedPenalty]) : target;
        }
        double change =
            std::abs(Sample(offsets_, line, car.station) - Sample(offsets_, car.target, car.station));
        ranked.emplace_back(speed / 3 - 0.2 * change - 0.15 * (native_laps_[line] - native_laps_[0]),
                            line + lines_ * mode);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<int> result;
    auto add = [&](int action) {
        if (std::find(result.begin(), result.end(), action) == result.end()) {
            result.push_back(action);
        }
    };
    if (Feasible(state, 0)) {
        add(lines_ * static_cast<int>(boost));
    }
    add(car.target + lines_ * static_cast<int>(boost));
    std::vector<int> rest;
    for (const auto &item : ranked) {
        if (std::find(result.begin(), result.end(), item.second) == result.end()) {
            rest.push_back(item.second);
        }
    }
    while (!rest.empty()) {
        std::size_t index = result.size() % 3 == 0 ? random_() % rest.size() : 0;
        add(rest[index]);
        rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(index));
    }
    return result;
}
std::uint64_t Planner::Observation(const State &state) const {
    std::uint64_t hash = 1469598103934665603ULL;
    for (int i = 0; i < state.count; ++i) {
        auto pose = Position(state.cars[i], state.cars[i].station, state.elapsed);
        for (double coordinate : {pose.x, pose.y}) {
            hash ^= static_cast<std::uint64_t>(std::llround(coordinate / 1.5));
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}
double Planner::Rollout(State state, int depth) const {
    double total = 0, discount = 1;
    for (int step = depth; step < static_cast<int>(settings_[HorizonSteps]) && !state.terminal; ++step) {
        int continuation = Feasible(state, 0) ? 0 : state.cars[0].target;
        int mode = Eligible(state, 0) ? 1 : 0;
        total += discount * Advance(state, continuation + lines_ * mode);
        discount *= std::exp(-settings_[StepSeconds] / settings_[DiscountSeconds]);
    }
    return total;
}
double Planner::Simulate(State state, int node, int depth) {
    maximum_depth_ = std::max(maximum_depth_, depth);
    if (depth >= static_cast<int>(settings_[HorizonSteps]) || state.terminal) {
        return 0;
    }
    if (nodes_[node].actions.empty()) {
        nodes_[node].actions = Actions(state);
    }
    int width = std::min(static_cast<int>(nodes_[node].actions.size()),
                         std::max(2, static_cast<int>(std::ceil(2 * std::sqrt(nodes_[node].visits + 1)))));
    int selected = nodes_[node].actions[0];
    double best = -std::numeric_limits<double>::infinity();
    for (int index = 0; index < width; ++index) {
        int action = nodes_[node].actions[index], visits = nodes_[node].counts[action];
        double score = visits == 0 ? 1e12 - index
                                   : nodes_[node].sums[action] / visits +
                                         settings_[Exploration] *
                                             std::sqrt(std::log(nodes_[node].visits + 1.0) / visits);
        if (score > best) {
            best = score;
            selected = action;
        }
    }
    double value = Advance(state, selected);
    if (!state.terminal && depth + 1 < static_cast<int>(settings_[HorizonSteps])) {
        Edge key{node, selected, Observation(state)};
        auto found = children_.find(key);
        double future;
        if (found == children_.end()) {
            int child = static_cast<int>(nodes_.size());
            nodes_.emplace_back();
            children_.emplace(key, child);
            future = Rollout(state, depth + 1);
        } else {
            future = Simulate(state, found->second, depth + 1);
        }
        value += std::exp(-settings_[StepSeconds] / settings_[DiscountSeconds]) * future;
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
    maximum_depth_ = 0;
    std::array<int, MaxCars> intents{};
    int completed = 0;
    double baseline_sum = 0;
    for (int iteration = 0; iteration < static_cast<int>(settings_[IterationLimit]); ++iteration) {
        for (int car = 1; car < count; ++car) {
            std::discrete_distribution<int> distribution(beliefs + (car - 1) * lines_,
                                                         beliefs + car * lines_);
            intents[car] = distribution(random_);
        }
        State initial = Initial(input, count, intents.data());
        Simulate(initial, 0, 0);
        baseline_sum += Rollout(initial, 0);
        completed += 1;
        if (nodes_[0].actions.size() == 1) {
            break;
        }
        double milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        if (settings_[BudgetMilliseconds] > 0 && milliseconds >= settings_[BudgetMilliseconds]) {
            break;
        }
    }
    const auto &root = nodes_[0];
    int selected = root.actions.front();
    for (int action : root.actions) {
        if (root.counts[action] > root.counts[selected] ||
            (root.counts[action] == root.counts[selected] && root.counts[action] > 0 &&
             root.sums[action] / root.counts[action] > root.sums[selected] / root.counts[selected])) {
            selected = action;
        }
    }
    int tree_action = selected;
    State initial = Initial(input, count, intents.data());
    int baseline =
        (Feasible(initial, 0) ? 0 : initial.cars[0].target) + lines_ * static_cast<int>(Eligible(initial, 0));
    double baseline_value = baseline_sum / completed;
    if (root.sums[selected] / root.counts[selected] <= baseline_value) {
        selected = baseline;
    }
    output[0] = selected;
    output[1] = completed;
    output[2] = static_cast<double>(nodes_.size());
    output[3] = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    output[4] = Eligible(Initial(input, count, intents.data()), 0) ? 1 : 0;
    output[5] = maximum_depth_;
    output[6 + lines_ * 6] = baseline_value;
    output[7 + lines_ * 6] = tree_action;
    for (int action = 0; action < lines_ * 2; ++action) {
        output[6 + action] = root.counts[action] > 0 ? root.sums[action] / root.counts[action]
                                                     : std::numeric_limits<double>::quiet_NaN();
        output[6 + lines_ * 2 + action] = root.counts[action];
        output[6 + lines_ * 4 + action] =
            std::find(root.actions.begin(), root.actions.end(), action) != root.actions.end() ? 1 : 0;
    }
}
void Planner::Predict(const double *input, int count, const int *intents, int action, int steps,
                      double *output) {
    State state = Initial(input, count, intents);
    double reward = 0;
    for (int step = 0; step < steps && !state.terminal; ++step) {
        reward += Advance(state, action, false);
    }
    for (int i = 0; i < count; ++i) {
        output[i * 3] = state.cars[i].station;
        output[i * 3 + 1] = state.cars[i].speed;
        output[i * 3 + 2] = Position(state.cars[i], state.cars[i].station, state.elapsed).lane;
    }
    output[count * 3] = reward;
    output[count * 3 + 1] = state.terminal ? 1 : 0;
}
} // namespace racing_mcts
namespace {
thread_local std::string error;
}
extern "C" {
int mcts_abi_version() {
    return 5;
}
void *mcts_create(const double *settings, const double *paths, const double *target_speeds,
                  const double *positions, const double *offsets, const double *speeds, const double *factors,
                  const double *curvature, const double *centre, const double *node_scales,
                  const double *native_laps, const double *tracking_errors) {
    try {
        return new racing_mcts::Planner(settings, paths, target_speeds, positions, offsets, speeds, factors,
                                        curvature, centre, node_scales, native_laps, tracking_errors);
    } catch (const std::exception &exception) {
        error = exception.what();
        return nullptr;
    }
}
void mcts_destroy(void *planner) {
    delete static_cast<racing_mcts::Planner *>(planner);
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
int mcts_predict(void *planner, const double *input, int count, const int *intents, int action, int steps,
                 double *output) {
    try {
        static_cast<racing_mcts::Planner *>(planner)->Predict(input, count, intents, action, steps, output);
        return 1;
    } catch (const std::exception &exception) {
        error = exception.what();
        return 0;
    }
}
const char *mcts_error() {
    return error.c_str();
}
}
