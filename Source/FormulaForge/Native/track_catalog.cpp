#include "track_catalog.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {

#include "track_data/silverstone_survey.inc"

constexpr TrackControlPoint kSilverstoneCenterline[] = {
    {69.383f, -231.257f}, {36.068f, -193.943f}, {2.221f, -157.113f},
    {-31.985f, -120.623f}, {-27.338f, -73.692f}, {-2.542f, -30.313f},
    {15.126f, 16.343f}, {5.213f, 64.687f}, {-20.059f, 107.749f},
    {-51.210f, 146.877f}, {-27.604f, 174.107f}, {21.737f, 180.218f},
    {12.329f, 219.488f}, {-29.693f, 246.500f}, {-77.965f, 251.382f},
    {-120.283f, 224.996f}, {-161.225f, 196.256f}, {-202.275f, 167.671f},
    {-243.297f, 139.046f}, {-283.869f, 109.789f}, {-323.281f, 78.992f},
    {-361.299f, 46.488f}, {-398.383f, 12.918f}, {-394.731f, -26.491f},
    {-348.237f, -44.663f}, {-341.694f, -90.265f}, {-386.074f, -96.504f},
    {-425.461f, -65.726f}, {-461.804f, -31.423f}, {-490.944f, 9.121f},
    {-500.000f, 57.212f}, {-495.054f, 106.984f}, {-488.398f, 156.560f},
    {-481.412f, 206.092f}, {-473.509f, 255.481f}, {-463.985f, 304.588f},
    {-439.124f, 346.000f}, {-391.999f, 361.470f}, {-342.084f, 364.083f},
    {-292.115f, 361.982f}, {-242.569f, 355.250f}, {-193.862f, 343.924f},
    {-145.002f, 333.435f}, {-95.688f, 338.896f}, {-48.772f, 335.832f},
    {-7.091f, 308.264f}, {40.907f, 301.647f}, {88.430f, 314.353f},
    {126.910f, 286.184f}, {141.594f, 238.423f}, {171.764f, 198.932f},
    {209.070f, 165.609f}, {246.434f, 132.351f}, {283.766f, 99.055f},
    {320.987f, 65.637f}, {358.022f, 32.012f}, {394.779f, -1.915f},
    {430.785f, -36.636f}, {465.549f, -72.600f}, {497.683f, -110.809f},
    {500.000f, -158.685f}, {463.483f, -190.580f}, {414.292f, -199.308f},
    {369.072f, -220.217f}, {324.573f, -243.063f}, {279.695f, -265.157f},
    {265.997f, -301.100f}, {257.515f, -346.531f}, {212.174f, -364.083f},
    {167.229f, -344.996f}, {134.503f, -307.202f}, {102.177f, -269.029f},
};

constexpr TrackElevationPoint kSilverstoneElevation[] = {
    {0.0f, 4.2f},    {620.0f, 6.0f},   {1180.0f, 1.8f}, {1810.0f, 0.0f},
    {2510.0f, 3.1f}, {3250.0f, 8.4f},  {3990.0f, 11.2f}, {4750.0f, 7.1f},
    {5360.0f, 3.5f}, {5891.0f, 4.2f},
};

constexpr TrackWidthPoint kSilverstoneWidth[] = {
    {0.0f, 15.0f},    {620.0f, 13.0f},  {1280.0f, 12.0f}, {1870.0f, 15.0f},
    {2640.0f, 12.0f}, {3500.0f, 14.0f}, {4370.0f, 13.0f}, {5050.0f, 16.0f},
    {5540.0f, 14.0f}, {5891.0f, 15.0f},
};

constexpr TrackBankPoint kSilverstoneBank[] = {
    {0.0f, 0.0f},     {150.0f, 0.0f},   {247.0f, 1.8f},   {390.0f, 0.0f},
    {620.0f, 0.0f},   {736.0f, 2.0f},   {820.0f, 0.0f},   {901.0f, -2.0f},
    {1040.0f, 0.0f},  {1710.0f, 0.0f},  {1856.0f, -1.7f}, {1945.0f, 0.0f},
    {2044.0f, 2.1f},  {2200.0f, 0.0f},  {2780.0f, 0.0f},  {2946.0f, 2.4f},
    {3130.0f, 0.0f},  {3350.0f, 0.0f},  {3434.0f, -2.0f}, {3515.0f, 0.0f},
    {3599.0f, 2.1f},  {3680.0f, 0.0f},  {3765.0f, -1.8f}, {3900.0f, 0.0f},
    {4750.0f, 0.0f},  {4907.0f, 2.2f},  {5070.0f, 0.0f},  {5319.0f, -2.0f},
    {5420.0f, 0.0f},  {5567.0f, 2.2f},  {5760.0f, 0.0f},  {5891.0f, 0.0f},
};

constexpr TrackRunoffZone kSilverstoneRunoff[] = {
    {175.0f, 365.0f, 1, TrackRunoffSurface::Asphalt, 20.0f},
    {625.0f, 825.0f, 1, TrackRunoffSurface::Asphalt, 24.0f},
    {815.0f, 1020.0f, -1, TrackRunoffSurface::Asphalt, 20.0f},
    {1740.0f, 1950.0f, -1, TrackRunoffSurface::Gravel, 18.0f},
    {1950.0f, 2210.0f, 1, TrackRunoffSurface::Gravel, 16.0f},
    {2830.0f, 3090.0f, 1, TrackRunoffSurface::Gravel, 24.0f},
    {3340.0f, 3495.0f, -1, TrackRunoffSurface::Grass, 15.0f},
    {3480.0f, 3650.0f, 1, TrackRunoffSurface::Gravel, 17.0f},
    {3625.0f, 3810.0f, -1, TrackRunoffSurface::Grass, 14.0f},
    {4800.0f, 5050.0f, 1, TrackRunoffSurface::Gravel, 25.0f},
    {5240.0f, 5410.0f, -1, TrackRunoffSurface::Gravel, 18.0f},
    {5450.0f, 5780.0f, 1, TrackRunoffSurface::Gravel, 20.0f},
};

constexpr TrackTurnExpectation kSilverstoneTurns[] = {
    {"Abbey", 0.042f, TrackTurnDirection::Right},
    {"Village", 0.125f, TrackTurnDirection::Right},
    {"The Loop", 0.153f, TrackTurnDirection::Left},
    {"Luffield", 0.347f, TrackTurnDirection::Right},
    {"Copse", 0.500f, TrackTurnDirection::Right},
    {"Maggotts", 0.583f, TrackTurnDirection::Left},
    {"Becketts", 0.611f, TrackTurnDirection::Right},
    {"Stowe", 0.833f, TrackTurnDirection::Right},
    {"Vale", 0.903f, TrackTurnDirection::Left},
};

constexpr std::array<TrackCatalogEntry, 1> kCatalog = {{
    {TrackLayoutId::Silverstone,
     "Silverstone",
     "Silverstone Circuit",
     "United Kingdom",
     "Fast airfield sweepers with the Arena loop, Copse, Maggotts-Becketts, Hangar Straight and Club.",
     "historic-airfield",
     5891.0f,
     18,
     0.0f,
     11.336290f,
     true,
     1.0f,
     true,
     kSilverstoneSurveyCenterline,
     kSilverstoneSurveyElevation,
     kSilverstoneSurveyWidth,
     kSilverstoneSurveyBank,
     kSilverstoneRunoff,
     {}},
}};
float wrapDistance(float distance, float totalLength) noexcept {
    if (!(totalLength > 0.0f) || !std::isfinite(distance)) {
        return 0.0f;
    }
    distance = std::fmod(distance, totalLength);
    return distance < 0.0f ? distance + totalLength : distance;
}

template <typename Station, typename Value>
float sampleStations(std::span<const Station> stations, float distanceMeters, float totalLength,
                     Value value) noexcept {
    if (stations.empty()) {
        return 0.0f;
    }
    const float distance = wrapDistance(distanceMeters, totalLength);
    const auto next = std::upper_bound(stations.begin(), stations.end(), distance,
                                       [](float d, const Station& station) { return d < station.distanceMeters; });
    if (next == stations.begin()) {
        return value(stations.front());
    }
    if (next == stations.end()) {
        return value(stations.back());
    }
    const Station& a = *(next - 1);
    const Station& b = *next;
    const float span = std::max(0.001f, b.distanceMeters - a.distanceMeters);
    const float t = (distance - a.distanceMeters) / span;
    return value(a) + (value(b) - value(a)) * t;
}

}  // namespace

std::span<const TrackCatalogEntry> trackCatalog() noexcept { return kCatalog; }

const TrackCatalogEntry* findTrackCatalogEntry(TrackLayoutId id) noexcept {
    const auto found = std::find_if(kCatalog.begin(), kCatalog.end(),
                                    [id](const TrackCatalogEntry& entry) { return entry.id == id; });
    return found == kCatalog.end() ? nullptr : &*found;
}

float sampleTrackElevationMeters(const TrackCatalogEntry& track, float distanceMeters) noexcept {
    return sampleStations(track.elevationProfile, distanceMeters, track.targetLengthMeters,
                          [](const TrackElevationPoint& point) { return point.elevationMeters; });
}

float sampleTrackWidthMeters(const TrackCatalogEntry& track, float distanceMeters) noexcept {
    return sampleStations(track.widthProfile, distanceMeters, track.targetLengthMeters,
                          [](const TrackWidthPoint& point) { return point.roadWidthMeters; });
}

float sampleTrackBankDegrees(const TrackCatalogEntry& track, float distanceMeters) noexcept {
    return sampleStations(track.bankProfile, distanceMeters, track.targetLengthMeters,
                          [](const TrackBankPoint& point) { return point.angleDegrees; });
}

std::span<const TrackTurnExpectation> trackTurnExpectations(TrackLayoutId id) noexcept {
    switch (id) {
        case TrackLayoutId::Silverstone:
            return kSilverstoneTurns;
    }
    return {};
}

TrackShapeAuditResult auditTrackCatalogShape(const TrackCatalogEntry& track) noexcept {
    TrackShapeAuditResult result;
    if (track.centerline.size() < 4) {
        return result;
    }

    float minX = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float minY = std::numeric_limits<float>::max();
    float maxY = std::numeric_limits<float>::lowest();
    std::vector<float> cumulative(track.centerline.size() + 1, 0.0f);
    for (std::size_t i = 0; i < track.centerline.size(); ++i) {
        const TrackControlPoint& a = track.centerline[i];
        const TrackControlPoint& b = track.centerline[(i + 1) % track.centerline.size()];
        minX = std::min(minX, a.x);
        maxX = std::max(maxX, a.x);
        minY = std::min(minY, a.y);
        maxY = std::max(maxY, a.y);
        result.signedArea += 0.5f * (a.x * b.y - b.x * a.y);
        cumulative[i + 1] = cumulative[i] + std::hypot(b.x - a.x, b.y - a.y);
    }
    result.aspectRatio = (maxX - minX) / std::max(0.001f, maxY - minY);

    float expectedAspect = 1.0f;
    int expectedIntersections = 0;
    switch (track.id) {
        case TrackLayoutId::Silverstone:
            expectedAspect = 1.38f;
            break;
    }
    result.aspectMatches = std::abs(result.aspectRatio - expectedAspect) <= expectedAspect * 0.12f;
    const float visibleOrientation = result.signedArea * (track.mirrorCenterlineY ? 1.0f : -1.0f);
    result.directionMatches = track.clockwise ? visibleOrientation < 0.0f : visibleOrientation > 0.0f;

    const auto cross = [](float ax, float ay, float bx, float by) { return ax * by - ay * bx; };
    const std::size_t count = track.centerline.size();
    for (std::size_t i = 0; i < count; ++i) {
        const TrackControlPoint& a = track.centerline[i];
        const TrackControlPoint& b = track.centerline[(i + 1) % count];
        const float rx = b.x - a.x;
        const float ry = b.y - a.y;
        for (std::size_t j = i + 1; j < count; ++j) {
            const std::size_t separation = j - i;
            if (separation <= 2 || separation >= count - 2) {
                continue;
            }
            const TrackControlPoint& c = track.centerline[j];
            const TrackControlPoint& d = track.centerline[(j + 1) % count];
            const float sx = d.x - c.x;
            const float sy = d.y - c.y;
            const float denominator = cross(rx, ry, sx, sy);
            if (std::abs(denominator) < 0.00001f) {
                continue;
            }
            const float qx = c.x - a.x;
            const float qy = c.y - a.y;
            const float t = cross(qx, qy, sx, sy) / denominator;
            const float u = cross(qx, qy, rx, ry) / denominator;
            if (t > 0.0001f && t < 0.9999f && u > 0.0001f && u < 0.9999f) {
                ++result.selfIntersections;
            }
        }
    }
    result.intersectionsMatch = result.selfIntersections == expectedIntersections;

    const auto pointAtFraction = [&](float fraction) {
        fraction -= std::floor(fraction);
        const float target = cumulative.back() * fraction;
        const auto upper = std::upper_bound(cumulative.begin(), cumulative.end(), target);
        const std::size_t index = std::min<std::size_t>(count - 1,
            static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, upper - cumulative.begin() - 1)));
        const float segmentLength = std::max(0.0001f, cumulative[index + 1] - cumulative[index]);
        const float t = (target - cumulative[index]) / segmentLength;
        const TrackControlPoint& a = track.centerline[index];
        const TrackControlPoint& b = track.centerline[(index + 1) % count];
        return TrackControlPoint{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
    };

    for (const TrackTurnExpectation& expected : trackTurnExpectations(track.id)) {
        constexpr float kTurnWindow = 0.018f;
        const TrackControlPoint before = pointAtFraction(expected.lapFraction - kTurnWindow);
        const TrackControlPoint center = pointAtFraction(expected.lapFraction);
        const TrackControlPoint after = pointAtFraction(expected.lapFraction + kTurnWindow);
        const float firstX = center.x - before.x;
        const float firstY = center.y - before.y;
        const float secondX = after.x - center.x;
        const float secondY = after.y - center.y;
        const float sourceTurn = std::atan2(cross(firstX, firstY, secondX, secondY),
                                            firstX * secondX + firstY * secondY);
        const float signedTurn = sourceTurn * (track.mirrorCenterlineY ? 1.0f : -1.0f);
        const float expectedSign = static_cast<float>(static_cast<int>(expected.direction));
        ++result.landmarkChecks;
        if (signedTurn * expectedSign < 0.08f) {
            ++result.landmarkFailures;
        }
    }
    return result;
}
