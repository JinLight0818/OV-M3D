import Foundation

public struct CalibrationSample: Equatable, Sendable {
    public var predictedDepthM: Double
    public var trueDistanceM: Double

    public init(predictedDepthM: Double, trueDistanceM: Double) {
        self.predictedDepthM = predictedDepthM
        self.trueDistanceM = trueDistanceM
    }
}

public enum ScaleCalibration {
    public static func ratio(for sample: CalibrationSample) -> Double? {
        guard sample.predictedDepthM.isFinite, sample.predictedDepthM > 0,
              sample.trueDistanceM.isFinite, sample.trueDistanceM > 0 else {
            return nil
        }
        return sample.trueDistanceM / sample.predictedDepthM
    }

    public static func scale(from samples: [CalibrationSample]) -> Double? {
        let ratios = samples.compactMap(ratio(for:)).sorted()
        guard !ratios.isEmpty else { return nil }
        let middle = ratios.count / 2
        if ratios.count % 2 == 1 {
            return ratios[middle]
        }
        return (ratios[middle - 1] + ratios[middle]) / 2
    }

    public static func apply(scale: Double, to depthM: Double) -> Double? {
        guard scale.isFinite, scale > 0, depthM.isFinite, depthM > 0 else {
            return nil
        }
        return depthM * scale
    }
}

public struct CalibrationProfile: Codable, Equatable, Sendable {
    public var deviceKey: String
    public var scale: Double
    public var sampleCount: Int
    public var updatedAtUTC: String

    public init(
        deviceKey: String,
        scale: Double,
        sampleCount: Int,
        updatedAtUTC: String = SnapshotTime.now()
    ) {
        self.deviceKey = deviceKey
        self.scale = scale
        self.sampleCount = sampleCount
        self.updatedAtUTC = updatedAtUTC
    }

    private enum CodingKeys: String, CodingKey {
        case deviceKey = "device_key"
        case scale
        case sampleCount = "sample_count"
        case updatedAtUTC = "updated_at_utc"
    }
}

public enum CalibrationKey {
    public static func make(
        deviceModel: String,
        imageSize: PixelSize,
        source: String = "mono"
    ) -> String {
        let model = deviceModel
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: " ", with: "_")
        let safeModel = model.isEmpty ? "unknown-device" : model
        return "mn.ovm3d.calibration.\(source).\(safeModel).\(imageSize.width)x\(imageSize.height)"
    }
}
