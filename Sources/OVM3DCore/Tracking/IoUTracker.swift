import Foundation

public struct DetectionInput: Equatable, Sendable {
    public var box: BoundingBox
    public var confidence: Double
    public var label: String

    public init(box: BoundingBox, confidence: Double, label: String) {
        self.box = box
        self.confidence = confidence
        self.label = label
    }
}

public struct TrackedDetection: Equatable, Sendable {
    public var trackID: Int
    public var box: BoundingBox
    public var confidence: Double
    public var label: String

    public init(trackID: Int, box: BoundingBox, confidence: Double, label: String) {
        self.trackID = trackID
        self.box = box
        self.confidence = confidence
        self.label = label
    }
}

public struct TrackerParameters: Equatable, Sendable {
    public var highConfidence: Double
    public var lowConfidence: Double
    public var highConfidenceIoU: Double
    public var lowConfidenceIoU: Double
    public var maximumLostFrames: Int
    public var confirmAfterHits: Int

    public static let standard = TrackerParameters()

    public init(
        highConfidence: Double = 0.25,
        lowConfidence: Double = 0.10,
        highConfidenceIoU: Double = 0.80,
        lowConfidenceIoU: Double = 0.50,
        maximumLostFrames: Int = 30,
        confirmAfterHits: Int = 1
    ) {
        self.highConfidence = highConfidence
        self.lowConfidence = lowConfidence
        self.highConfidenceIoU = highConfidenceIoU
        self.lowConfidenceIoU = lowConfidenceIoU
        self.maximumLostFrames = max(1, maximumLostFrames)
        self.confirmAfterHits = max(1, confirmAfterHits)
    }
}

/// Lightweight ByteTrack-style tracker: confident detections are associated first,
/// weak boxes may recover an existing track in a second association stage. Motion is
/// represented by the previous box only; smoothing happens in `TrackSmoother`.
public final class IoUTracker {
    private struct Track {
        var trackID: Int
        var box: BoundingBox
        var confidence: Double
        var label: String
        var lastFrame: Int
        var hits: Int
    }

    public private(set) var parameters: TrackerParameters
    private var tracks: [Track] = []
    private var nextTrackID = 1
    private var frameIndex = 0

    public init(parameters: TrackerParameters = .standard) {
        self.parameters = parameters
    }

    public func reset() {
        tracks.removeAll(keepingCapacity: true)
        nextTrackID = 1
        frameIndex = 0
    }

    public func update(_ detections: [DetectionInput]) -> [TrackedDetection] {
        frameIndex += 1
        let clean = detections.filter {
            $0.box.isValid && $0.confidence.isFinite && $0.confidence >= parameters.lowConfidence
        }
        let high = clean.filter { $0.confidence >= parameters.highConfidence }
        let low = clean.filter {
            $0.confidence >= parameters.lowConfidence
                && $0.confidence < parameters.highConfidence
        }

        var matchedTrackIndices = Set<Int>()
        var matchedHighIndices = Set<Int>()

        let highMatches = associate(
            tracks: tracks.enumerated().map { (index: $0.offset, valid: true, track: $0.element) },
            detections: high,
            minimumIoU: parameters.highConfidenceIoU
        )
        for (trackIndex, detectionIndex) in highMatches {
            tracks[trackIndex].box = high[detectionIndex].box
            tracks[trackIndex].confidence = high[detectionIndex].confidence
            tracks[trackIndex].label = high[detectionIndex].label
            tracks[trackIndex].lastFrame = frameIndex
            tracks[trackIndex].hits += 1
            matchedTrackIndices.insert(trackIndex)
            matchedHighIndices.insert(detectionIndex)
        }

        let remainingTrackIndices = tracks.indices.filter { !matchedTrackIndices.contains($0) }
        var matchedLowIndices = Set<Int>()
        let lowMatches = associateIndices(
            trackIndices: remainingTrackIndices,
            detections: low,
            minimumIoU: parameters.lowConfidenceIoU
        )
        for (trackIndex, detectionIndex) in lowMatches {
            tracks[trackIndex].box = low[detectionIndex].box
            tracks[trackIndex].confidence = low[detectionIndex].confidence
            tracks[trackIndex].label = low[detectionIndex].label
            tracks[trackIndex].lastFrame = frameIndex
            tracks[trackIndex].hits += 1
            matchedTrackIndices.insert(trackIndex)
            matchedLowIndices.insert(detectionIndex)
        }

        for (index, detection) in high.enumerated() where !matchedHighIndices.contains(index) {
            tracks.append(
                Track(
                    trackID: nextTrackID,
                    box: detection.box,
                    confidence: detection.confidence,
                    label: detection.label,
                    lastFrame: frameIndex,
                    hits: 1
                )
            )
            nextTrackID += 1
        }

        _ = matchedLowIndices
        tracks.removeAll {
            frameIndex - $0.lastFrame > parameters.maximumLostFrames
        }

        return tracks
            .filter { $0.lastFrame == frameIndex && $0.hits >= parameters.confirmAfterHits }
            .sorted { $0.trackID < $1.trackID }
            .map {
                TrackedDetection(
                    trackID: $0.trackID,
                    box: $0.box,
                    confidence: $0.confidence,
                    label: $0.label
                )
            }
    }

    private func associate(
        tracks: [(index: Int, valid: Bool, track: Track)],
        detections: [DetectionInput],
        minimumIoU: Double
    ) -> [(Int, Int)] {
        var candidates: [(trackIndex: Int, detectionIndex: Int, score: Double)] = []
        for (trackIndex, _, track) in tracks {
            for (detectionIndex, detection) in detections.enumerated()
            where detection.label == track.label {
                let iou = track.box.intersectionOverUnion(with: detection.box)
                if iou >= minimumIoU {
                    candidates.append((trackIndex, detectionIndex, iou))
                }
            }
        }
        candidates.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.trackIndex != $1.trackIndex {
                return $0.trackIndex < $1.trackIndex
            }
            return $0.detectionIndex < $1.detectionIndex
        }
        var usedTracks = Set<Int>()
        var usedDetections = Set<Int>()
        var result: [(Int, Int)] = []
        for candidate in candidates {
            guard !usedTracks.contains(candidate.trackIndex),
                  !usedDetections.contains(candidate.detectionIndex) else { continue }
            usedTracks.insert(candidate.trackIndex)
            usedDetections.insert(candidate.detectionIndex)
            result.append((candidate.trackIndex, candidate.detectionIndex))
        }
        return result
    }

    private func associateIndices(
        trackIndices: [Int],
        detections: [DetectionInput],
        minimumIoU: Double
    ) -> [(Int, Int)] {
        guard !trackIndices.isEmpty, !detections.isEmpty else { return [] }
        var candidates: [(trackIndex: Int, detectionIndex: Int, score: Double)] = []
        for trackIndex in trackIndices {
            let track = tracks[trackIndex]
            for (detectionIndex, detection) in detections.enumerated()
            where detection.label == track.label {
                let iou = track.box.intersectionOverUnion(with: detection.box)
                if iou >= minimumIoU {
                    candidates.append((trackIndex, detectionIndex, iou))
                }
            }
        }
        candidates.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.trackIndex != $1.trackIndex {
                return $0.trackIndex < $1.trackIndex
            }
            return $0.detectionIndex < $1.detectionIndex
        }
        var usedTracks = Set<Int>()
        var usedDetections = Set<Int>()
        var result: [(Int, Int)] = []
        for candidate in candidates {
            guard !usedTracks.contains(candidate.trackIndex),
                  !usedDetections.contains(candidate.detectionIndex) else { continue }
            usedTracks.insert(candidate.trackIndex)
            usedDetections.insert(candidate.detectionIndex)
            result.append((candidate.trackIndex, candidate.detectionIndex))
        }
        return result
    }
}
