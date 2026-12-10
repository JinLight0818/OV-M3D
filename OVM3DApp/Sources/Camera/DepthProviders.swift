import ARKit
import CoreImage
import CoreML
import CoreVideo
import Foundation
import OVM3DCore

enum DepthProviderError: LocalizedError {
    case modelMissing
    case unsupportedInput
    case inferenceFailed(String)
    case unexpectedOutput
    case notMetric

    var errorDescription: String? {
        switch self {
        case .modelMissing:
            return "Гүний Core ML загвар олдсонгүй. scripts/fetch_models.sh болон scripts/export_coreml.py-г Mac дээр ажиллуулна уу."
        case .unsupportedInput:
            return "Гүний загварын оролтын төрөл танигдсангүй."
        case .inferenceFailed(let message):
            return "Гүний загварын ажиллагааны алдаа: \(message)"
        case .unexpectedOutput:
            return "Гүний загварын гаралтын хэлбэр тохирохгүй байна."
        case .notMetric:
            return "Гүний загвар метрээр гаралт өгөхгүй байна. Метрийн Depth Anything V2 Small загварыг экспортлоно уу."
        }
    }
}

protocol DepthProvider {
    var deviceLabel: String { get }
    func depthMap(
        frame: ARFrame,
        orientedImage: CGImage,
        rotation: ImageRotation
    ) throws -> DepthMap?
}

final class LiDARDepthProvider: DepthProvider {
    let deviceLabel = "LiDAR (ARKit)"

    func depthMap(
        frame: ARFrame,
        orientedImage: CGImage,
        rotation: ImageRotation
    ) throws -> DepthMap? {
        // VERIFY-ON-MAC: ARDepthData is Float32 metres and confidence is 0/1/2.
        guard let sceneDepth = frame.sceneDepth ?? frame.smoothedSceneDepth else {
            return nil
        }
        let depthBuffer = sceneDepth.depthMap
        let confidenceBuffer = sceneDepth.confidenceMap
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }
        if let confidenceBuffer {
            CVPixelBufferLockBaseAddress(confidenceBuffer, .readOnly)
        }
        defer {
            if let confidenceBuffer {
                CVPixelBufferUnlockBaseAddress(confidenceBuffer, .readOnly)
            }
        }

        let width = CVPixelBufferGetWidth(depthBuffer)
        let height = CVPixelBufferGetHeight(depthBuffer)
        guard width > 0, height > 0,
              let depthBase = CVPixelBufferGetBaseAddress(depthBuffer)?
                .assumingMemoryBound(to: Float32.self) else {
            throw DepthProviderError.unexpectedOutput
        }
        let depthStride = CVPixelBufferGetBytesPerRow(depthBuffer) / MemoryLayout<Float32>.size
        let confidenceBase: UnsafeMutablePointer<UInt8>? = {
            guard let confidenceBuffer,
                  let pointer = CVPixelBufferGetBaseAddress(confidenceBuffer) else {
                return nil
            }
            return pointer.assumingMemoryBound(to: UInt8.self)
        }()
        let confidenceStride = confidenceBuffer.map {
            CVPixelBufferGetBytesPerRow($0)
        } ?? 0

        var values = [Float](repeating: .nan, count: width * height)
        var confidences = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                let confidence = confidenceBase.map {
                    Float($0[y * confidenceStride + x])
                } ?? 2.0
                confidences[y * width + x] = confidence
                let value = depthBase[y * depthStride + x]
                values[y * width + x] = confidence >= 1.0 ? value : .nan
            }
        }
        let native = try DepthMap(
            width: width,
            height: height,
            values: values,
            confidence: confidences
        )
        return native.rotated(rotation)
    }
}

final class CoreMLDepthProvider: DepthProvider {
    static let modelNames = [
        "DepthAnythingV2MetricIndoorSmall",
        "OVM3DDepthMetric",
    ]

    let deviceLabel = "Core ML (метрийн гүн)"
    private let model: MLModel
    private let inputName: String
    private let inputSize: PixelSize
    private let outputNames: [String]
    private let context = CIContext(options: [.cacheIntermediates: false])

    init(bundle: Bundle = .main) throws {
        guard let url = Self.modelURL(in: bundle) else {
            throw DepthProviderError.modelMissing
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        // VERIFY-ON-MAC: the compiled model is the metric indoor Small export.
        let loadedModel = try MLModel(contentsOf: url, configuration: configuration)
        guard let input = loadedModel.modelDescription.inputDescriptionsByName.first(where: {
            $0.value.type == .image
        }), let imageConstraint = input.value.imageConstraint else {
            throw DepthProviderError.unsupportedInput
        }
        model = loadedModel
        inputName = input.key
        inputSize = PixelSize(
            width: imageConstraint.pixelsWide,
            height: imageConstraint.pixelsHigh
        )
        outputNames = Array(loadedModel.modelDescription.outputDescriptionsByName.keys)
    }

    private static func modelURL(in bundle: Bundle) -> URL? {
        for name in modelNames {
            if let url = bundle.url(forResource: name, withExtension: "mlmodelc") {
                return url
            }
        }
        return nil
    }

    func depthMap(
        frame: ARFrame,
        orientedImage: CGImage,
        rotation: ImageRotation
    ) throws -> DepthMap? {
        guard let buffer = ImageFactory.pixelBuffer(
            from: orientedImage,
            width: inputSize.width,
            height: inputSize.height
        ) else {
            throw DepthProviderError.unexpectedOutput
        }
        let input = try MLDictionaryFeatureProvider(dictionary: [
            inputName: MLFeatureValue(pixelBuffer: buffer),
        ])
        let prediction: MLFeatureProvider
        do {
            prediction = try model.prediction(from: input)
        } catch {
            throw DepthProviderError.inferenceFailed(error.localizedDescription)
        }
        for name in outputNames {
            guard let value = prediction.featureValue(for: name) else { continue }
            if let array = value.multiArrayValue {
                let depth = try Self.depthMap(from: array)
                try Self.validateMetric(depth)
                return depth
            }
            if let buffer = value.imageBufferValue {
                let depth = try Self.depthMap(from: buffer)
                try Self.validateMetric(depth)
                return depth
            }
        }
        throw DepthProviderError.unexpectedOutput
    }

    private static func validateMetric(_ depth: DepthMap) throws {
        // The metric model emits metres. Sample rather than sorting the whole
        // map every frame; a relative model normally emits 0...1 or 0...255.
        let step = max(1, depth.values.count / 2_048)
        var samples: [Float] = []
        samples.reserveCapacity(depth.values.count / step + 1)
        for index in stride(from: 0, to: depth.values.count, by: step) {
            let value = depth.values[index]
            if value.isFinite, value > 0 {
                samples.append(value)
            }
        }
        guard !samples.isEmpty else { throw DepthProviderError.notMetric }
        let median = DepthMath.median(samples) ?? 0
        guard median.isFinite, median > 0.01, median < 100 else {
            throw DepthProviderError.notMetric
        }
    }

    private static func depthMap(from buffer: CVPixelBuffer) throws -> DepthMap {
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer), width > 0, height > 0 else {
            throw DepthProviderError.unexpectedOutput
        }
        let format = CVPixelBufferGetPixelFormatType(buffer)
        var values = [Float](repeating: .nan, count: width * height)
        if format == kCVPixelFormatType_OneComponent32Float
            || format == kCVPixelFormatType_DepthFloat32 {
            let pointer = base.assumingMemoryBound(to: Float32.self)
            let stride = CVPixelBufferGetBytesPerRow(buffer) / MemoryLayout<Float32>.size
            for y in 0..<height {
                for x in 0..<width {
                    let value = pointer[y * stride + x]
                    values[y * width + x] = value.isFinite && value > 0 ? value : .nan
                }
            }
        } else if format == kCVPixelFormatType_OneComponent16Half
            || format == kCVPixelFormatType_DepthFloat16 {
            let pointer = base.assumingMemoryBound(to: UInt16.self)
            let stride = CVPixelBufferGetBytesPerRow(buffer) / MemoryLayout<UInt16>.size
            for y in 0..<height {
                for x in 0..<width {
                    let value = Float(Float16(bitPattern: pointer[y * stride + x]))
                    values[y * width + x] = value.isFinite && value > 0 ? value : .nan
                }
            }
        } else {
            throw DepthProviderError.unexpectedOutput
        }
        return try DepthMap(width: width, height: height, values: values)
    }

    private static func depthMap(from array: MLMultiArray) throws -> DepthMap {
        let shape = array.shape.map(\.intValue)
        guard shape.count >= 2 else { throw DepthProviderError.unexpectedOutput }
        let height: Int
        let width: Int
        let yAxis: Int
        let xAxis: Int
        if shape.count == 2 {
            height = shape[0]
            width = shape[1]
            yAxis = 0
            xAxis = 1
        } else if shape.last == 1 {
            height = shape[shape.count - 3]
            width = shape[shape.count - 2]
            yAxis = shape.count - 3
            xAxis = shape.count - 2
        } else {
            height = shape[shape.count - 2]
            width = shape[shape.count - 1]
            yAxis = shape.count - 2
            xAxis = shape.count - 1
        }
        guard width > 0, height > 0 else { throw DepthProviderError.unexpectedOutput }
        let strides = array.strides.map(\.intValue)
        let baseIndex = (0..<shape.count).reduce(0) { partial, axis in
            if axis == yAxis || axis == xAxis { return partial }
            return partial
        }
        var values = [Float](repeating: .nan, count: width * height)
        let pointer = array.dataPointer
        switch array.dataType {
        case .float32:
            let typed = pointer.assumingMemoryBound(to: Float32.self)
            for y in 0..<height {
                for x in 0..<width {
                    let offset = baseIndex + y * strides[yAxis] + x * strides[xAxis]
                    let value = typed[offset]
                    values[y * width + x] = value.isFinite && value > 0 ? value : .nan
                }
            }
        case .float16:
            let typed = pointer.assumingMemoryBound(to: UInt16.self)
            for y in 0..<height {
                for x in 0..<width {
                    let offset = baseIndex + y * strides[yAxis] + x * strides[xAxis]
                    let value = Float(Float16(bitPattern: typed[offset]))
                    values[y * width + x] = value.isFinite && value > 0 ? value : .nan
                }
            }
        case .double:
            let typed = pointer.assumingMemoryBound(to: Double.self)
            for y in 0..<height {
                for x in 0..<width {
                    let offset = baseIndex + y * strides[yAxis] + x * strides[xAxis]
                    let raw = typed[offset]
                    let value = Float(raw)
                    values[y * width + x] = value.isFinite && value > 0 ? value : .nan
                }
            }
        case .int32:
            let typed = pointer.assumingMemoryBound(to: Int32.self)
            for y in 0..<height {
                for x in 0..<width {
                    let offset = baseIndex + y * strides[yAxis] + x * strides[xAxis]
                    let value = Float(typed[offset])
                    values[y * width + x] = value.isFinite && value > 0 ? value : .nan
                }
            }
        @unknown default:
            throw DepthProviderError.unexpectedOutput
        }
        return try DepthMap(width: width, height: height, values: values)
    }
}
