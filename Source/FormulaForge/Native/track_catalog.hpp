#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "track_types.hpp"

struct TrackWidthPoint {
    float distanceMeters = 0.0f;
    float roadWidthMeters = 12.0f;
};

struct TrackCatalogEntry {
    TrackLayoutId id{};
    std::string_view displayName;
    float targetLengthMeters = 0.0f;
    float startPhase = 0.0f;
    float centerlineScale = 1.0f;
    bool mirrorCenterlineY = true;
    std::span<const TrackControlPoint> centerline;
    std::span<const TrackElevationPoint> elevationProfile;
    std::span<const TrackWidthPoint> widthProfile;
    std::span<const TrackBankPoint> bankProfile;
};

const TrackCatalogEntry* findTrackCatalogEntry(TrackLayoutId id) noexcept;

float sampleTrackElevationMeters(const TrackCatalogEntry& track, float distanceMeters) noexcept;
float sampleTrackWidthMeters(const TrackCatalogEntry& track, float distanceMeters) noexcept;
float sampleTrackBankDegrees(const TrackCatalogEntry& track, float distanceMeters) noexcept;
