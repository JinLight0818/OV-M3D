import Foundation

public enum DepthMapError: Error, Equatable {
    case invalidSize
    case valueCountMismatch
    case invalidScale
}

public struct DepthMap: Equatable, Sendable {
    public let width: Int
    public let height: Int
    public private(set) var values: [Float]
    public private(set) var confidence: [Float]?

    public var size: PixelSize { PixelSize(width: width, height: height) }

    public init(
        width: Int,
        height: Int,
        values: [Float],
        confidence: [Float]? = nil
    ) throws {
        guard width > 0, height > 0 else { throw DepthMapError.invalidSize }
        guard values.count == width * height else {
            throw DepthMapError.valueCountMismatch
        }
        if let confidence, confidence.count != values.count {
            throw DepthMapError.valueCountMismatch
        }
        self.width = width
        self.height = height
        self.values = values
        self.confidence = confidence
    }

    public init(size: PixelSize, values: [Float], confidence: [Float]? = nil) throws {
        try self.init(
            width: size.width,
            height: size.height,
            values: values,
            confidence: confidence
        )
    }

    public func rawValue(x: Int, y: Int) -> Float {
        guard x >= 0, x < width, y >= 0, y < height else { return .nan }
        return values[y * width + x]
    }

    public func confidenceValue(x: Int, y: Int) -> Float? {
        guard x >= 0, x < width, y >= 0, y < height, let confidence else {
            return nil
        }
        return confidence[y * width + x]
    }

    public func scaled(by factor: Double) throws -> DepthMap {
        guard factor.isFinite, factor > 0 else { throw DepthMapError.invalidScale }
        let scaledValues = values.map { value -> Float in
            guard value.isFinite, value > 0 else { return value }
            return Float(Double(value) * factor)
        }
        return try DepthMap(
            width: width,
            height: height,
            values: scaledValues,
            confidence: confidence
        )
    }

    public func rotated(_ rotation: ImageRotation) -> DepthMap {
        guard rotation != .up else { return self }
        let outputSize = rotation.rotated(size: size)
        let outputWidth = outputSize.width
        let outputHeight = outputSize.height
        var output = [Float](repeating: .nan, count: outputWidth * outputHeight)
        var outputConfidence: [Float]? = confidence == nil
            ? nil
            : [Float](repeating: .nan, count: outputWidth * outputHeight)

        for y in 0..<outputHeight {
            for x in 0..<outputWidth {
                let source: (Int, Int)
                switch rotation {
                case .up:
                    source = (x, y)
                case .clockwise:
                    source = (y, height - 1 - x)
                case .counterClockwise:
                    source = (width - 1 - y, x)
                case .upsideDown:
                    source = (width - 1 - x, height - 1 - y)
                }
                guard source.0 >= 0, source.0 < width,
                      source.1 >= 0, source.1 < height else { continue }
                output[y * outputWidth + x] = values[source.1 * width + source.0]
                if let confidence {
                    outputConfidence?[y * outputWidth + x] =
                        confidence[source.1 * width + source.0]
                }
            }
        }
        return try! DepthMap(
            width: outputWidth,
            height: outputHeight,
            values: output,
            confidence: outputConfidence
        )
    }

    /// Valid-aware bilinear resize. Invalid source pixels do not poison a valid neighbourhood.
    public func resized(width targetWidth: Int, height targetHeight: Int) -> DepthMap {
        guard targetWidth > 0, targetHeight > 0 else {
            return self
        }
        if targetWidth == width, targetHeight == height { return self }
        var output = [Float](repeating: .nan, count: targetWidth * targetHeight)
        var outputConfidence: [Float]? = confidence == nil
            ? nil
            : [Float](repeating: .nan, count: targetWidth * targetHeight)
        let scaleX = Double(width) / Double(targetWidth)
        let scaleY = Double(height) / Double(targetHeight)

        for ty in 0..<targetHeight {
            let sourceY = (Double(ty) + 0.5) * scaleY - 0.5
            let y0 = max(0, min(height - 1, Int(floor(sourceY))))
            let y1 = max(0, min(height - 1, y0 + 1))
            let wy = max(0, min(1, sourceY - Double(y0)))
            for tx in 0..<targetWidth {
                let sourceX = (Double(tx) + 0.5) * scaleX - 0.5
                let x0 = max(0, min(width - 1, Int(floor(sourceX))))
                let x1 = max(0, min(width - 1, x0 + 1))
                let wx = max(0, min(1, sourceX - Double(x0)))
                let candidates: [(Int, Int, Double)] = [
                    (x0, y0, (1 - wx) * (1 - wy)),
                    (x1, y0, wx * (1 - wy)),
                    (x0, y1, (1 - wx) * wy),
                    (x1, y1, wx * wy),
                ]
                var weighted = 0.0
                var weightSum = 0.0
                for (x, y, weight) in candidates where weight > 0 {
                    let value = values[y * width + x]
                    guard value.isFinite, value > 0 else { continue }
                    weighted += Double(value) * weight
                    weightSum += weight
                }
                guard weightSum > 0 else { continue }
                output[ty * targetWidth + tx] = Float(weighted / weightSum)
                if let confidence {
                    let sourceConfidenceY = max(
                        0,
                        min(height - 1, Int(round(Double(ty) * scaleY)))
                    )
                    let sourceConfidenceX = max(
                        0,
                        min(width - 1, Int(round(Double(tx) * scaleX)))
                    )
                    let nearest = confidence[sourceConfidenceY * width + sourceConfidenceX]
                    outputConfidence?[ty * targetWidth + tx] = nearest
                }
            }
        }
        return try! DepthMap(
            width: targetWidth,
            height: targetHeight,
            values: output,
            confidence: outputConfidence
        )
    }
}
