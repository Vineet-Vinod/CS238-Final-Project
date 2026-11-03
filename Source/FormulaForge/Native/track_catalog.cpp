#include "track_catalog.hpp"

#include <algorithm>
#include <cmath>

namespace {

#include "track_data/silverstone_survey.inc"

constexpr TrackCatalogEntry kSilverstone = {
    TrackLayoutId::Silverstone, "Silverstone", 5891.0f, 0.0f, 1.0f, true,
    kSilverstoneSurveyCenterline, kSilverstoneSurveyElevation,
    kSilverstoneSurveyWidth, kSilverstoneSurveyBank,
};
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

const TrackCatalogEntry* findTrackCatalogEntry(TrackLayoutId id) noexcept {
    return id == kSilverstone.id ? &kSilverstone : nullptr;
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
