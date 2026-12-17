import Foundation

public enum MeasurementMode: String, CaseIterable, Codable, Equatable, Sendable {
    case object = "object"
    case ruler = "ruler"
    case both = "both"

    public var usesDetector: Bool {
        self == .object || self == .both
    }
}

public enum DepthSource: String, CaseIterable, Codable, Equatable, Sendable {
    case lidar
    case monocular

    public var snapshotMode: String {
        switch self {
        case .lidar: return "lidar"
        case .monocular: return "mono"
        }
    }

    public var displayName: String {
        switch self {
        case .lidar: return "LiDAR"
        case .monocular: return "Монокуляр"
        }
    }
}

public struct FrameMeasurements: Equatable, Sendable {
    public var frameIndex: Int
    public var objects: [ObjectMeasurement]
    public var pairs: [ObjectPair]

    public init(frameIndex: Int, objects: [ObjectMeasurement], pairs: [ObjectPair]) {
        self.frameIndex = frameIndex
        self.objects = objects
        self.pairs = pairs
    }

    public static let empty = FrameMeasurements(frameIndex: 0, objects: [], pairs: [])
}

/// Shared, Linux-testable measurement pipeline. The UI feeds tracked detections and
/// an oriented depth map; all object sampling, smoothing and pairing happens here.
public final class FrameAnalyzer {
    public var sampling: SamplingParameters
    public var smoothing: TrackSmoother
    public var tracker: IoUTracker
    public var proximityThreshold: Double
    private var lastSourceID: String?

    public init(
        sampling: SamplingParameters = .standard,
        smoothing: TrackSmoother = TrackSmoother(),
        tracker: IoUTracker = IoUTracker(),
        proximityThreshold: Double = PairMath.proximityThresholdMeters
    ) {
        self.sampling = sampling
        self.smoothing = smoothing
        self.tracker = tracker
        self.proximityThreshold = proximityThreshold
    }

    public func reset() {
        tracker.reset()
        smoothing.reset()
        lastSourceID = nil
    }

    public func analyze(
        detections: [DetectionInput],
        depth: DepthMap,
        imageSize: PixelSize,
        intrinsics: CameraIntrinsics,
        depthScale: Double = 1.0,
        frameIndex: Int,
        sourceID: String,
        mode: MeasurementMode
    ) throws -> FrameMeasurements {
        guard imageSize.isValid, depthScale.isFinite, depthScale > 0 else {
            throw GeometryError.invalidParameter
        }
        if let lastSourceID, lastSourceID != sourceID {
            reset()
        }
        lastSourceID = sourceID

        guard mode.usesDetector else {
            smoothing.retain(liveTrackIDs: [])
            return FrameMeasurements(frameIndex: frameIndex, objects: [], pairs: [])
        }

        let tracked = tracker.update(detections)
        guard let depthForMeasurements = try? depth.scaled(by: depthScale) else {
            return FrameMeasurements(frameIndex: frameIndex, objects: [], pairs: [])
        }
        let depthIntrinsics: CameraIntrinsics
        do {
            depthIntrinsics = try intrinsics.scaledForDepth(
                depthWidth: depth.width,
                depthHeight: depth.height,
                imageWidth: imageSize.width,
                imageHeight: imageSize.height
            )
        } catch {
            return FrameMeasurements(frameIndex: frameIndex, objects: [], pairs: [])
        }

        var objects: [ObjectMeasurement] = []
        var liveIDs = Set<Int>()
        for detection in tracked {
            liveIDs.insert(detection.trackID)
            guard let depthBox = detection.box.scaled(from: imageSize, to: depth.size),
                  let geometry = ObjectMeasurer.measure(
                    in: depthForMeasurements,
                    box: depthBox,
                    intrinsics: depthIntrinsics,
                    parameters: sampling
                  ) else {
                continue
            }
            let smoothed = smoothing.update(
                trackID: detection.trackID,
                measurement: geometry,
                sourceID: sourceID
            )
            objects.append(
                ObjectMeasurement(
                    trackID: detection.trackID,
                    label: detection.label,
                    confidence: detection.confidence,
                    box: detection.box,
                    geometry: smoothed
                )
            )
        }
        smoothing.retain(liveTrackIDs: liveIDs)
        let pairs = PairMath.pairs(from: objects, threshold: proximityThreshold)
            .map { pair in
                ObjectPair(
                    ids: pair.ids,
                    distanceM: pair.distanceM,
                    isNear: pair.isNear
                )
            }
        return FrameMeasurements(frameIndex: frameIndex, objects: objects, pairs: pairs)
    }
}

public final class LatestMailbox<Value> {
    private let lock = NSLock()
    private var value: Value?
    private var putCount = 0
    private var takeCount = 0

    public init() {}

    public func put(_ newValue: Value) {
        lock.lock()
        value = newValue
        putCount += 1
        lock.unlock()
    }

    @discardableResult
    public func take() -> Value? {
        lock.lock()
        defer { lock.unlock() }
        let result = value
        value = nil
        if result != nil { takeCount += 1 }
        return result
    }

    public var isEmpty: Bool {
        lock.lock()
        defer { lock.unlock() }
        return value == nil
    }

    public var statistics: (put: Int, take: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (putCount, takeCount)
    }
}
