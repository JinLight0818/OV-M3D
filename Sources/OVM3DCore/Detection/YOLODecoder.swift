import Foundation

public struct ModelTensor: Equatable, Sendable {
    public var shape: [Int]
    public var values: [Float]

    public init(shape: [Int], values: [Float]) throws {
        guard shape.allSatisfy({ $0 > 0 }),
              shape.reduce(1, *) == values.count else {
            throw YOLODecodeError.invalidShape
        }
        self.shape = shape
        self.values = values
    }
}

public enum YOLODecodeError: Error, Equatable {
    case invalidShape
    case classCountMismatch
    case invalidOptions
}

public enum YOLOCoordinateSpace: String, Codable, Sendable {
    case inputPixels
    case normalized
}

public struct LetterboxTransform: Equatable, Sendable {
    public var imageSize: PixelSize
    public var inputSize: PixelSize
    public var scale: Double
    public var resizedSize: PixelSize
    public var paddingX: Double
    public var paddingY: Double

    public init(imageSize: PixelSize, inputSize: PixelSize) throws {
        guard imageSize.isValid, inputSize.isValid else {
            throw GeometryError.invalidSize
        }
        self.imageSize = imageSize
        self.inputSize = inputSize
        scale = min(
            Double(inputSize.width) / Double(imageSize.width),
            Double(inputSize.height) / Double(imageSize.height)
        )
        let resizedWidth = Int(round(Double(imageSize.width) * scale))
        let resizedHeight = Int(round(Double(imageSize.height) * scale))
        resizedSize = PixelSize(
            width: max(1, min(inputSize.width, resizedWidth)),
            height: max(1, min(inputSize.height, resizedHeight))
        )
        paddingX = (Double(inputSize.width) - Double(resizedSize.width)) / 2
        paddingY = (Double(inputSize.height) - Double(resizedSize.height)) / 2
    }

    public func sourceBox(fromInput box: BoundingBox) -> BoundingBox {
        BoundingBox(
            x1: (box.x1 - paddingX) / scale,
            y1: (box.y1 - paddingY) / scale,
            x2: (box.x2 - paddingX) / scale,
            y2: (box.y2 - paddingY) / scale
        )
    }

    public func inputBox(fromSource box: BoundingBox) -> BoundingBox {
        BoundingBox(
            x1: box.x1 * scale + paddingX,
            y1: box.y1 * scale + paddingY,
            x2: box.x2 * scale + paddingX,
            y2: box.y2 * scale + paddingY
        )
    }
}

public struct DecodedDetection: Equatable, Sendable {
    public var box: BoundingBox
    public var confidence: Double
    public var classIndex: Int
    public var label: String

    public init(box: BoundingBox, confidence: Double, classIndex: Int, label: String) {
        self.box = box
        self.confidence = confidence
        self.classIndex = classIndex
        self.label = label
    }
}

public struct YOLODecodingOptions: Equatable, Sendable {
    public var confidenceThreshold: Double
    public var iouThreshold: Double
    public var coordinateSpace: YOLOCoordinateSpace
    public var enabledClassIndices: [Int]?

    public init(
        confidenceThreshold: Double = 0.25,
        iouThreshold: Double = 0.45,
        coordinateSpace: YOLOCoordinateSpace = .inputPixels,
        enabledClassIndices: [Int]? = nil
    ) {
        self.confidenceThreshold = confidenceThreshold
        self.iouThreshold = iouThreshold
        self.coordinateSpace = coordinateSpace
        self.enabledClassIndices = enabledClassIndices
    }
}

/// Decodes the raw Ultralytics YOLO-World Core ML tensor. It accepts both
/// `[1, 4+C, N]` and `[1, N, 4+C]` layouts and performs class-aware NMS.
public enum YOLODecoder {
    public static func decode(
        tensor: ModelTensor,
        classNames: [String],
        letterbox: LetterboxTransform,
        options: YOLODecodingOptions = YOLODecodingOptions()
    ) throws -> [DecodedDetection] {
        guard !classNames.isEmpty,
              options.confidenceThreshold >= 0,
              options.confidenceThreshold <= 1,
              options.iouThreshold >= 0,
              options.iouThreshold <= 1 else {
            throw YOLODecodeError.invalidOptions
        }
        let requiredChannels = 4 + classNames.count
        let shape = tensor.shape
        guard shape.count == 2 || shape.count == 3 else {
            throw YOLODecodeError.invalidShape
        }
        let last = shape[shape.count - 1]
        let secondLast = shape[shape.count - 2]
        let channelsLast: Bool
        let channels: Int
        if last == requiredChannels {
            channelsLast = true
            channels = last
        } else if secondLast == requiredChannels {
            channelsLast = false
            channels = secondLast
        } else if last >= requiredChannels, secondLast > last {
            // Recent exporters may pad class scores to a multiple of 80.
            channelsLast = true
            channels = last
        } else if secondLast >= requiredChannels, last > secondLast {
            channelsLast = false
            channels = secondLast
        } else if last < requiredChannels, secondLast >= requiredChannels {
            channelsLast = false
            channels = secondLast
        } else if secondLast < requiredChannels, last >= requiredChannels {
            channelsLast = true
            channels = last
        } else {
            throw YOLODecodeError.classCountMismatch
        }
        let anchors = channelsLast ? secondLast : last
        guard channels >= requiredChannels,
              anchors > 0,
              anchors * channels == tensor.values.count else {
            throw YOLODecodeError.invalidShape
        }

        var enabled = Set<Int>()
        if let indices = options.enabledClassIndices {
            guard !indices.isEmpty else { return [] }
            for index in indices {
                guard index >= 0, index < classNames.count else {
                    throw YOLODecodeError.invalidOptions
                }
                enabled.insert(index)
            }
        } else {
            enabled = Set(0..<classNames.count)
        }

        var candidates: [DecodedDetection] = []
        candidates.reserveCapacity(min(anchors, 512))
        for anchor in 0..<anchors {
            func value(channel: Int) -> Float {
                if channelsLast {
                    return tensor.values[anchor * channels + channel]
                }
                return tensor.values[channel * anchors + anchor]
            }

            let cx = Double(value(channel: 0))
            let cy = Double(value(channel: 1))
            let width = Double(value(channel: 2))
            let height = Double(value(channel: 3))
            guard cx.isFinite, cy.isFinite, width.isFinite, height.isFinite,
                  width > 0, height > 0 else {
                continue
            }
            var bestClass = -1
            var bestScore = -Double.infinity
            for classIndex in enabled {
                let score = Double(value(channel: 4 + classIndex))
                guard score.isFinite else { continue }
                if score > bestScore {
                    bestScore = score
                    bestClass = classIndex
                }
            }
            guard bestClass >= 0, bestScore >= options.confidenceThreshold else {
                continue
            }

            var box: BoundingBox
            if options.coordinateSpace == .normalized {
                box = BoundingBox(
                    x1: (cx - width / 2) * Double(letterbox.inputSize.width),
                    y1: (cy - height / 2) * Double(letterbox.inputSize.height),
                    x2: (cx + width / 2) * Double(letterbox.inputSize.width),
                    y2: (cy + height / 2) * Double(letterbox.inputSize.height)
                )
            } else {
                box = BoundingBox(
                    x1: cx - width / 2,
                    y1: cy - height / 2,
                    x2: cx + width / 2,
                    y2: cy + height / 2
                )
            }
            box = letterbox.sourceBox(fromInput: box)
            guard let clipped = box.clipped(to: letterbox.imageSize) else { continue }
            candidates.append(
                DecodedDetection(
                    box: clipped,
                    confidence: bestScore,
                    classIndex: bestClass,
                    label: classNames[bestClass]
                )
            )
        }

        return nonMaximumSuppression(candidates, iouThreshold: options.iouThreshold)
    }

    /// Decodes the two-array layout produced by recent Ultralytics Core ML exports:
    /// `confidence` is anchors × (possibly padded) classes and `coordinates` is
    /// anchors × [cx, cy, w, h] normalized to the model input. Both axis orders
    /// are accepted so the Mac-side output can be verified without changing the app.
    public static func decodeSplit(
        confidence: ModelTensor,
        coordinates: ModelTensor,
        classNames: [String],
        letterbox: LetterboxTransform,
        options: YOLODecodingOptions = YOLODecodingOptions()
    ) throws -> [DecodedDetection] {
        guard !classNames.isEmpty,
              options.confidenceThreshold >= 0,
              options.confidenceThreshold <= 1,
              options.iouThreshold >= 0,
              options.iouThreshold <= 1 else {
            throw YOLODecodeError.invalidOptions
        }
        let classCount = classNames.count
        let coordinateShape = coordinates.shape
        guard coordinateShape.count >= 2,
              coordinateShape.count <= 3 else {
            throw YOLODecodeError.invalidShape
        }
        let coordinateLast = coordinateShape[coordinateShape.count - 1]
        let coordinateSecondLast = coordinateShape[coordinateShape.count - 2]
        let coordinatesLast: Bool
        let anchors: Int
        if coordinateLast == 4 {
            coordinatesLast = true
            anchors = coordinateSecondLast
        } else if coordinateSecondLast == 4 {
            coordinatesLast = false
            anchors = coordinateLast
        } else {
            throw YOLODecodeError.invalidShape
        }
        guard anchors > 0, coordinates.values.count >= anchors * 4 else {
            throw YOLODecodeError.invalidShape
        }

        let confidenceShape = confidence.shape
        guard confidenceShape.count >= 2,
              confidenceShape.count <= 3 else {
            throw YOLODecodeError.invalidShape
        }
        let confidenceLast = confidenceShape[confidenceShape.count - 1]
        let confidenceSecondLast = confidenceShape[confidenceShape.count - 2]
        let anchorsLast: Bool
        let confidenceChannels: Int
        if confidenceLast == anchors {
            anchorsLast = false
            confidenceChannels = confidenceSecondLast
        } else if confidenceSecondLast == anchors {
            anchorsLast = true
            confidenceChannels = confidenceLast
        } else {
            throw YOLODecodeError.invalidShape
        }
        guard confidenceChannels >= classCount,
              confidence.values.count >= anchors * confidenceChannels else {
            throw YOLODecodeError.classCountMismatch
        }

        var enabled = Set<Int>()
        if let indices = options.enabledClassIndices {
            guard !indices.isEmpty else { return [] }
            for index in indices {
                guard index >= 0, index < classCount else {
                    throw YOLODecodeError.invalidOptions
                }
                enabled.insert(index)
            }
        } else {
            enabled = Set(0..<classCount)
        }

        var candidates: [DecodedDetection] = []
        for anchor in 0..<anchors {
            func confidenceValue(_ classIndex: Int) -> Float {
                if anchorsLast {
                    return confidence.values[anchor * confidenceChannels + classIndex]
                }
                return confidence.values[classIndex * anchors + anchor]
            }
            func coordinateValue(_ index: Int) -> Float {
                if coordinatesLast {
                    return coordinates.values[anchor * 4 + index]
                }
                return coordinates.values[index * anchors + anchor]
            }
            let cx = Double(coordinateValue(0))
            let cy = Double(coordinateValue(1))
            let width = Double(coordinateValue(2))
            let height = Double(coordinateValue(3))
            guard cx.isFinite, cy.isFinite, width.isFinite, height.isFinite,
                  width > 0, height > 0 else {
                continue
            }
            var bestClass = -1
            var bestScore = -Double.infinity
            for classIndex in enabled {
                let score = Double(confidenceValue(classIndex))
                guard score.isFinite else { continue }
                if score > bestScore {
                    bestScore = score
                    bestClass = classIndex
                }
            }
            guard bestClass >= 0, bestScore >= options.confidenceThreshold else {
                continue
            }
            let box = BoundingBox(
                x1: (cx - width / 2) * Double(letterbox.inputSize.width),
                y1: (cy - height / 2) * Double(letterbox.inputSize.height),
                x2: (cx + width / 2) * Double(letterbox.inputSize.width),
                y2: (cy + height / 2) * Double(letterbox.inputSize.height)
            )
            let source = letterbox.sourceBox(fromInput: box)
            guard let clipped = source.clipped(to: letterbox.imageSize) else { continue }
            candidates.append(
                DecodedDetection(
                    box: clipped,
                    confidence: bestScore,
                    classIndex: bestClass,
                    label: classNames[bestClass]
                )
            )
        }
        return nonMaximumSuppression(candidates, iouThreshold: options.iouThreshold)
    }

    private static func nonMaximumSuppression(
        _ candidates: [DecodedDetection],
        iouThreshold: Double
    ) -> [DecodedDetection] {
        let sorted = candidates.sorted {
            if $0.confidence != $1.confidence {
                return $0.confidence > $1.confidence
            }
            if $0.classIndex != $1.classIndex {
                return $0.classIndex < $1.classIndex
            }
            if $0.box.x1 != $1.box.x1 { return $0.box.x1 < $1.box.x1 }
            return $0.box.y1 < $1.box.y1
        }
        var kept: [DecodedDetection] = []
        for candidate in sorted {
            let suppressed = kept.contains {
                $0.classIndex == candidate.classIndex
                    && $0.box.intersectionOverUnion(with: candidate.box) > iouThreshold
            }
            if !suppressed {
                kept.append(candidate)
            }
        }
        return kept
    }
}
