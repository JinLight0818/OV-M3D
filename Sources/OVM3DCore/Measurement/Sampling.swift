import Foundation

public struct SamplingParameters: Equatable, Sendable {
    public var objectFraction: Double
    public var objectPercentile: Double
    public var validDepthRange: ClosedRange<Float>
    public var minimumValidRatio: Double
    public var confidenceMinimum: Float?

    public static let standard: SamplingParameters = {
        try! SamplingParameters()
    }()

    public init(
        objectFraction: Double = 0.38,
        objectPercentile: Double = 30,
        validDepthRange: ClosedRange<Float> = 0.05...20.0,
        minimumValidRatio: Double = 0.5,
        confidenceMinimum: Float? = nil
    ) throws {
        guard objectFraction > 0, objectFraction <= 1 else {
            throw GeometryError.invalidParameter
        }
        guard objectPercentile >= 0, objectPercentile <= 100 else {
            throw GeometryError.invalidParameter
        }
        guard validDepthRange.lowerBound > 0,
              validDepthRange.upperBound > validDepthRange.lowerBound,
              validDepthRange.lowerBound.isFinite,
              validDepthRange.upperBound.isFinite else {
            throw GeometryError.invalidParameter
        }
        guard minimumValidRatio >= 0, minimumValidRatio <= 1 else {
            throw GeometryError.invalidParameter
        }
        if let confidenceMinimum, !confidenceMinimum.isFinite {
            throw GeometryError.invalidParameter
        }
        self.objectFraction = objectFraction
        self.objectPercentile = objectPercentile
        self.validDepthRange = validDepthRange
        self.minimumValidRatio = minimumValidRatio
        self.confidenceMinimum = confidenceMinimum
    }
}

public enum DepthMath {
    public static func percentile(_ values: [Float], _ percentile: Double) -> Float? {
        guard !values.isEmpty, percentile.isFinite else { return nil }
        let ordered = values.sorted()
        let p = min(max(percentile, 0), 100)
        let rank = p / 100.0 * Double(ordered.count - 1)
        let lower = Int(floor(rank))
        let upper = Int(ceil(rank))
        if lower == upper {
            return ordered[lower]
        }
        let fraction = Float(rank - Double(lower))
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    }

    public static func median(_ values: [Float]) -> Float? {
        percentile(values, 50)
    }

    public static func isValidDepth(
        _ value: Float,
        parameters: SamplingParameters
    ) -> Bool {
        value.isFinite && value >= parameters.validDepthRange.lowerBound
            && value <= parameters.validDepthRange.upperBound
    }

    static func samples(
        depth: DepthMap,
        xRange: Range<Int>,
        yRange: Range<Int>,
        parameters: SamplingParameters
    ) -> [Float] {
        var output: [Float] = []
        output.reserveCapacity(xRange.count * yRange.count)
        for y in yRange {
            for x in xRange {
                let value = depth.rawValue(x: x, y: y)
                guard isValidDepth(value, parameters: parameters) else { continue }
                if let minimum = parameters.confidenceMinimum,
                   let confidence = depth.confidenceValue(x: x, y: y),
                   confidence < minimum {
                    continue
                }
                output.append(value)
            }
        }
        return output
    }
}

/// Object depth and visible-size measurements at the centre of a bounding box.
public enum ObjectMeasurer {
    public static func depth(
        in depth: DepthMap,
        box: BoundingBox,
        parameters: SamplingParameters = .standard
    ) -> Float? {
        guard let clipped = box.clipped(to: depth.size) else { return nil }
        let width = clipped.width
        let height = clipped.height
        guard width > 0, height > 0 else { return nil }
        let centre = clipped.center
        let regionWidth = width * parameters.objectFraction
        let regionHeight = height * parameters.objectFraction
        let x0 = max(0, min(depth.width, Int(floor(centre.x - regionWidth / 2))))
        let x1 = max(0, min(depth.width, Int(ceil(centre.x + regionWidth / 2))))
        let y0 = max(0, min(depth.height, Int(floor(centre.y - regionHeight / 2))))
        let y1 = max(0, min(depth.height, Int(ceil(centre.y + regionHeight / 2))))
        guard x1 > x0, y1 > y0 else { return nil }

        let patchCount = (x1 - x0) * (y1 - y0)
        let values = DepthMath.samples(
            depth: depth,
            xRange: x0..<x1,
            yRange: y0..<y1,
            parameters: parameters
        )
        guard !values.isEmpty,
              Double(values.count) / Double(patchCount) >= parameters.minimumValidRatio,
              let value = DepthMath.percentile(values, parameters.objectPercentile),
              DepthMath.isValidDepth(value, parameters: parameters) else {
            return nil
        }
        return value
    }

    public static func measure(
        in depth: DepthMap,
        box: BoundingBox,
        intrinsics: CameraIntrinsics,
        parameters: SamplingParameters = .standard
    ) -> ObjectGeometry? {
        guard let clipped = box.clipped(to: depth.size),
              let z = ObjectMeasurer.depth(
                in: depth,
                box: clipped,
                parameters: parameters
              ),
              let point = BackProjection.point(
                u: clipped.center.x,
                v: clipped.center.y,
                depth: Double(z),
                intrinsics: intrinsics
              ) else {
            return nil
        }
        let widthCM = clipped.width * Double(z) / intrinsics.fx * 100
        let heightCM = clipped.height * Double(z) / intrinsics.fy * 100
        guard widthCM.isFinite, heightCM.isFinite else { return nil }
        return ObjectGeometry(
            x: point.x,
            y: point.y,
            z: point.z,
            distanceM: point.magnitude,
            widthCM: widthCM,
            heightCM: heightCM
        )
    }
}

/// Single-pixel neighbourhood sampling used by the free A-to-B ruler.
public enum PointDepthSampler {
    public static func depth(
        in depth: DepthMap,
        point: PixelPoint,
        radius: Int = 3,
        percentile: Double = 50,
        parameters: SamplingParameters = .standard
    ) -> Float? {
        guard point.isFinite, radius >= 0, percentile >= 0, percentile <= 100 else {
            return nil
        }
        let x = Int(point.x.rounded())
        let y = Int(point.y.rounded())
        guard x >= 0, x < depth.width, y >= 0, y < depth.height else {
            return nil
        }
        let x0 = max(0, x - radius)
        let x1 = min(depth.width, x + radius + 1)
        let y0 = max(0, y - radius)
        let y1 = min(depth.height, y + radius + 1)
        let patchCount = (x1 - x0) * (y1 - y0)
        guard patchCount > 0 else { return nil }
        let values = DepthMath.samples(
            depth: depth,
            xRange: x0..<x1,
            yRange: y0..<y1,
            parameters: parameters
        )
        guard !values.isEmpty,
              Double(values.count) / Double(patchCount) >= parameters.minimumValidRatio,
              let value = DepthMath.percentile(values, percentile),
              value.isFinite, value > 0 else {
            return nil
        }
        return value
    }
}
