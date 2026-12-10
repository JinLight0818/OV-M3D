import Foundation

public struct ObjectGeometry: Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var z: Double
    public var distanceM: Double
    public var widthCM: Double
    public var heightCM: Double

    public init(
        x: Double,
        y: Double,
        z: Double,
        distanceM: Double,
        widthCM: Double,
        heightCM: Double
    ) {
        self.x = x
        self.y = y
        self.z = z
        self.distanceM = distanceM
        self.widthCM = widthCM
        self.heightCM = heightCM
    }

    public var xyz: Vector3 { Vector3(x: x, y: y, z: z) }
}

public struct ObjectMeasurement: Equatable, Sendable {
    public var trackID: Int
    public var label: String
    public var confidence: Double
    public var box: BoundingBox
    public var geometry: ObjectGeometry
    public var isNear: Bool

    public init(
        trackID: Int,
        label: String,
        confidence: Double,
        box: BoundingBox,
        geometry: ObjectGeometry,
        isNear: Bool = false
    ) {
        self.trackID = trackID
        self.label = label
        self.confidence = confidence
        self.box = box
        self.geometry = geometry
        self.isNear = isNear
    }
}

public struct ObjectPair: Equatable, Sendable {
    public var ids: [Int]
    public var distanceM: Double
    public var isNear: Bool

    public init(ids: [Int], distanceM: Double, isNear: Bool) {
        self.ids = ids
        self.distanceM = distanceM
        self.isNear = isNear
    }
}

public struct PointMeasurement: Equatable, Sendable {
    public var u: Double
    public var v: Double
    public var point: Vector3
    public var distanceM: Double

    public init(u: Double, v: Double, point: Vector3, distanceM: Double) {
        self.u = u
        self.v = v
        self.point = point
        self.distanceM = distanceM
    }
}

public struct PointPair: Equatable, Sendable {
    public var a: PointMeasurement
    public var b: PointMeasurement
    public var distanceM: Double
    public var deltaX: Double
    public var deltaY: Double
    public var deltaZ: Double

    public init(
        a: PointMeasurement,
        b: PointMeasurement,
        distanceM: Double,
        deltaX: Double,
        deltaY: Double,
        deltaZ: Double
    ) {
        self.a = a
        self.b = b
        self.distanceM = distanceM
        self.deltaX = deltaX
        self.deltaY = deltaY
        self.deltaZ = deltaZ
    }
}

public struct RulerMeasurement: Equatable, Sendable {
    public var frameIndex: Int
    public var pair: PointPair
    public var aSide: String
    public var bSide: String

    public init(
        frameIndex: Int,
        pair: PointPair,
        aSide: String = "rgb",
        bSide: String = "rgb"
    ) {
        self.frameIndex = frameIndex
        self.pair = pair
        self.aSide = aSide
        self.bSide = bSide
    }
}

public enum RulerMath {
    public static func measure(
        depth: DepthMap,
        a: PixelPoint,
        b: PixelPoint,
        intrinsics: CameraIntrinsics,
        radius: Int = 3,
        parameters: SamplingParameters = .standard,
        frameIndex: Int = 0
    ) -> RulerMeasurement? {
        guard let z1 = PointDepthSampler.depth(
                in: depth,
                point: a,
                radius: radius,
                percentile: 50,
                parameters: parameters
              ),
              let z2 = PointDepthSampler.depth(
                in: depth,
                point: b,
                radius: radius,
                percentile: 50,
                parameters: parameters
              ),
              let p1 = BackProjection.point(
                u: a.x,
                v: a.y,
                depth: Double(z1),
                intrinsics: intrinsics
              ),
              let p2 = BackProjection.point(
                u: b.x,
                v: b.y,
                depth: Double(z2),
                intrinsics: intrinsics
              ) else {
            return nil
        }
        let delta = Vector3(
            x: p2.x - p1.x,
            y: p2.y - p1.y,
            z: p2.z - p1.z
        )
        let first = PointMeasurement(u: a.x, v: a.y, point: p1, distanceM: p1.magnitude)
        let second = PointMeasurement(u: b.x, v: b.y, point: p2, distanceM: p2.magnitude)
        return RulerMeasurement(
            frameIndex: frameIndex,
            pair: PointPair(
                a: first,
                b: second,
                distanceM: delta.magnitude,
                deltaX: delta.x,
                deltaY: delta.y,
                deltaZ: delta.z
            )
        )
    }
}

public enum PairMath {
    public static let proximityThresholdMeters = 0.30

    public static func pairs(
        from objects: [ObjectMeasurement],
        threshold: Double = proximityThresholdMeters
    ) -> [ObjectPair] {
        guard objects.count > 1 else { return [] }
        let ordered = objects.sorted { $0.trackID < $1.trackID }
        var result: [ObjectPair] = []
        for first in 0..<(ordered.count - 1) {
            for second in (first + 1)..<ordered.count {
                let distance = ordered[first].geometry.xyz.distance(to: ordered[second].geometry.xyz)
                result.append(
                    ObjectPair(
                        ids: [ordered[first].trackID, ordered[second].trackID],
                        distanceM: distance,
                        isNear: distance <= threshold
                    )
                )
            }
        }
        return result
    }
}
