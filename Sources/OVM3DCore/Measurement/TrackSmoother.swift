import Foundation

public struct SmoothingParameters: Equatable, Sendable {
    public var alpha: Double
    public var maximumJumpMeters: Double
    public var maximumDepthRelativeJump: Double
    public var maximumDimensionRelativeJump: Double
    public var historyLimit: Int

    public static let standard = SmoothingParameters()

    public init(
        alpha: Double = 0.35,
        maximumJumpMeters: Double = 0.75,
        maximumDepthRelativeJump: Double = 0.35,
        maximumDimensionRelativeJump: Double = 0.50,
        historyLimit: Int = 15
    ) {
        self.alpha = min(max(alpha, 0.000_001), 1)
        self.maximumJumpMeters = maximumJumpMeters.isFinite && maximumJumpMeters > 0
            ? maximumJumpMeters
            : 0.75
        self.maximumDepthRelativeJump = maximumDepthRelativeJump.isFinite
            && maximumDepthRelativeJump > 0
            ? maximumDepthRelativeJump
            : 0.35
        self.maximumDimensionRelativeJump = maximumDimensionRelativeJump.isFinite
            && maximumDimensionRelativeJump > 0
            ? maximumDimensionRelativeJump
            : 0.50
        self.historyLimit = max(1, historyLimit)
    }

    public func isValid() -> Bool {
        alpha > 0 && alpha <= 1
    }
}

public final class TrackSmoother {
    private struct State {
        var values: [Double]
        var sourceID: String
        var age: Int
    }

    private var states: [Int: State] = [:]
    private var lastSourceID: String?
    public var parameters: SmoothingParameters

    public init(parameters: SmoothingParameters = .standard) {
        self.parameters = parameters
    }

    public var liveTrackIDs: Set<Int> { Set(states.keys) }

    @discardableResult
    public func update(
        trackID: Int,
        measurement: ObjectGeometry,
        sourceID: String
    ) -> ObjectGeometry {
        if let previousSource = lastSourceID, previousSource != sourceID {
            reset()
        }
        lastSourceID = sourceID

        let current = [
            measurement.x,
            measurement.y,
            measurement.z,
            measurement.widthCM,
            measurement.heightCM,
        ]
        guard current.allSatisfy({ $0.isFinite }) else { return measurement }

        var values = current
        if let previous = states[trackID] {
            let dx = current[0] - previous.values[0]
            let dy = current[1] - previous.values[1]
            let dz = current[2] - previous.values[2]
            let jump = (dx * dx + dy * dy + dz * dz).squareRoot()
            let depthBase = max(abs(previous.values[2]), 0.000_001)
            let depthJump = abs(dz) / depthBase
            let widthBase = max(abs(previous.values[3]), 0.000_001)
            let heightBase = max(abs(previous.values[4]), 0.000_001)
            let widthJump = abs(current[3] - previous.values[3]) / widthBase
            let heightJump = abs(current[4] - previous.values[4]) / heightBase
            let discontinuity = jump > parameters.maximumJumpMeters
                || depthJump > parameters.maximumDepthRelativeJump
                || widthJump > parameters.maximumDimensionRelativeJump
                || heightJump > parameters.maximumDimensionRelativeJump
            if !discontinuity {
                let alpha = parameters.alpha
                for index in values.indices {
                    values[index] = previous.values[index]
                        + alpha * (current[index] - previous.values[index])
                }
                states[trackID] = State(
                    values: values,
                    sourceID: sourceID,
                    age: min(parameters.historyLimit, previous.age + 1)
                )
            } else {
                states[trackID] = State(values: current, sourceID: sourceID, age: 0)
            }
        } else {
            states[trackID] = State(values: current, sourceID: sourceID, age: 0)
        }

        let point = Vector3(x: values[0], y: values[1], z: values[2])
        return ObjectGeometry(
            x: point.x,
            y: point.y,
            z: point.z,
            distanceM: point.magnitude,
            widthCM: values[3],
            heightCM: values[4]
        )
    }

    public func retain(liveTrackIDs: Set<Int>) {
        states = states.filter { liveTrackIDs.contains($0.key) }
    }

    public func reset() {
        states.removeAll(keepingCapacity: true)
        lastSourceID = nil
    }
}
