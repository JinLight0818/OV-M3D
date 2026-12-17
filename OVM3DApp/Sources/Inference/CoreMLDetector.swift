import CoreML
import Foundation
import OVM3DCore
import Vision

enum DetectorError: LocalizedError {
    case modelMissing
    case labelsMissing
    case invalidModel(String)
    case inferenceFailed(String)
    case unexpectedOutput

    var errorDescription: String? {
        switch self {
        case .modelMissing:
            return "Танигчийн Core ML загвар олдсонгүй. scripts/export_coreml.py-г Mac дээр ажиллуулна уу."
        case .labelsMissing:
            return "OVM3DDetector.labels.json файл олдсонгүй. Загварын ангиллын жагсаалтыг дахин экспортлоно уу."
        case .invalidModel(let message):
            return "Танигчийн загвар буруу байна: \(message)"
        case .inferenceFailed(let message):
            return "Танигчийн ажиллагааны алдаа: \(message)"
        case .unexpectedOutput:
            return "Танигчийн гаралтын хэлбэр танигдсангүй. scripts/export_coreml.py-г шинэчилнэ үү."
        }
    }
}

final class CoreMLDetector {
    let classNames: [String]
    let deviceLabel = "Vision / Core ML"
    private let model: VNCoreMLModel
    private let inputSize: PixelSize

    init(bundle: Bundle = .main) throws {
        guard let modelURL = Self.modelURL(in: bundle) else {
            throw DetectorError.modelMissing
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        // VERIFY-ON-MAC: inspect the exported Core ML output names and shapes.
        let mlModel = try MLModel(contentsOf: modelURL, configuration: configuration)
        model = try VNCoreMLModel(for: mlModel)
        classNames = try Self.loadClassNames(bundle: bundle)
        guard let imageConstraint = mlModel.modelDescription
            .inputDescriptionsByName
            .values
            .compactMap(\.imageConstraint)
            .first else {
            throw DetectorError.invalidModel("Зургийн оролтгүй")
        }
        inputSize = PixelSize(
            width: imageConstraint.pixelsWide,
            height: imageConstraint.pixelsHigh
        )
        guard !classNames.isEmpty else {
            throw DetectorError.labelsMissing
        }
    }

    private static func modelURL(in bundle: Bundle) -> URL? {
        for name in ["OVM3DDetector", "YOLOWorldOVM3D"] {
            if let url = bundle.url(forResource: name, withExtension: "mlmodelc") {
                return url
            }
        }
        return nil
    }

    private static func loadClassNames(bundle: Bundle) throws -> [String] {
        let urls = [
            bundle.url(forResource: "OVM3DDetector", withExtension: "labels.json"),
            bundle.url(forResource: "OVM3DDetector.labels", withExtension: "json"),
            bundle.url(forResource: "OVM3DDetector", withExtension: "json"),
        ].compactMap { $0 }
        guard let url = urls.first,
              let data = try? Data(contentsOf: url) else {
            throw DetectorError.labelsMissing
        }
        if let names = try? JSONDecoder().decode([String].self, from: data) {
            return names
        }
        if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let names = object["classes"] as? [String] {
                return names
            }
            if let names = object["names"] as? [String] {
                return names
            }
        }
        throw DetectorError.labelsMissing
    }

    func detect(
        in image: CGImage,
        imageSize: PixelSize,
        enabledClasses: [String]
    ) throws -> [DetectionInput] {
        // VERIFY-ON-MAC: Vision .scaleFit must match the letterbox transform.
        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = .scaleFit
        let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            throw DetectorError.inferenceFailed(error.localizedDescription)
        }
        guard let observations = request.results as? [VNCoreMLFeatureValueObservation],
              !observations.isEmpty else {
            throw DetectorError.unexpectedOutput
        }
        var arrays: [(name: String, tensor: ModelTensor)] = []
        for observation in observations {
            guard let value = observation.featureValue.multiArrayValue,
                  let tensor = try? Self.tensor(from: value) else {
                continue
            }
            arrays.append((observation.featureName, tensor))
        }
        guard !arrays.isEmpty else {
            throw DetectorError.unexpectedOutput
        }

        let enabledIndices = enabledClasses.compactMap { classNames.firstIndex(of: $0) }
        let selected = enabledIndices.isEmpty ? nil : enabledIndices
        let letterbox = try LetterboxTransform(imageSize: imageSize, inputSize: inputSize)

        if let coordinateArray = arrays.first(where: {
            $0.name.lowercased().contains("coordinate") || $0.tensor.shape.contains(4)
        }), let confidenceArray = arrays.first(where: {
            $0.name.lowercased().contains("confidence") || $0.name != coordinateArray.name
        }) {
            let options = YOLODecodingOptions(
                confidenceThreshold: 0.10,
                iouThreshold: 0.45,
                enabledClassIndices: selected
            )
            if let detections = try? YOLODecoder.decodeSplit(
                confidence: confidenceArray.tensor,
                coordinates: coordinateArray.tensor,
                classNames: classNames,
                letterbox: letterbox,
                options: options
            ), !detections.isEmpty {
                return detections.map(Self.input)
            }
        }

        for entry in arrays {
            let coordinateSpace = inferCoordinateSpace(
                tensor: entry.tensor,
                classCount: classNames.count
            )
            let options = YOLODecodingOptions(
                confidenceThreshold: 0.10,
                iouThreshold: 0.45,
                coordinateSpace: coordinateSpace,
                enabledClassIndices: selected
            )
            if let detections = try? YOLODecoder.decode(
                tensor: entry.tensor,
                classNames: classNames,
                letterbox: letterbox,
                options: options
            ), !detections.isEmpty {
                return detections.map(Self.input)
            }
        }
        return []
    }

    private static func input(_ detection: DecodedDetection) -> DetectionInput {
        DetectionInput(
            box: detection.box,
            confidence: detection.confidence,
            label: detection.label
        )
    }

    private func inferCoordinateSpace(
        tensor: ModelTensor,
        classCount: Int
    ) -> YOLOCoordinateSpace {
        let requiredChannels = 4 + classCount
        let shape = tensor.shape
        guard shape.count >= 2 else { return .inputPixels }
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
            return .inputPixels
        }
        let anchors = channelsLast ? secondLast : last
        guard channels >= requiredChannels, anchors > 0,
              anchors * channels == tensor.values.count else {
            return .inputPixels
        }
        let sampleCount = min(anchors, 128)
        var maximum = 0.0
        for anchor in 0..<sampleCount {
            for channel in 0..<4 {
                let value: Float
                if channelsLast {
                    value = tensor.values[anchor * channels + channel]
                } else {
                    value = tensor.values[channel * anchors + anchor]
                }
                if value.isFinite {
                    maximum = max(maximum, abs(Double(value)))
                }
            }
        }
        return maximum <= 2.0 ? .normalized : .inputPixels
    }

    private static func tensor(from array: MLMultiArray) throws -> ModelTensor {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        var values = [Float](repeating: 0, count: array.count)
        let pointer = array.dataPointer
        let axisCount = shape.count
        for linear in 0..<array.count {
            var remainder = linear
            var offset = 0
            if axisCount > 0 {
                for axis in stride(from: axisCount - 1, through: 0, by: -1) {
                    let dimension = shape[axis]
                    guard dimension > 0 else { continue }
                    let coordinate = remainder % dimension
                    remainder /= dimension
                    offset += coordinate * strides[axis]
                }
            }
            switch array.dataType {
            case .float32:
                values[linear] = pointer.assumingMemoryBound(to: Float32.self)[offset]
            case .float16:
                let raw = pointer.assumingMemoryBound(to: UInt16.self)[offset]
                values[linear] = Float(Float16(bitPattern: raw))
            case .double:
                let raw = pointer.assumingMemoryBound(to: Double.self)[offset]
                values[linear] = Float(raw)
            case .int32:
                let raw = pointer.assumingMemoryBound(to: Int32.self)[offset]
                values[linear] = Float(raw)
            @unknown default:
                throw DetectorError.unexpectedOutput
            }
        }
        return try ModelTensor(shape: shape, values: values)
    }
}
