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

public struct AffineFit: Equatable, Sendable {
    public var a: Double
    public var b: Double

    public init(a: Double, b: Double) {
        self.a = a
        self.b = b
    }

    public func predict(_ rawM: Double) -> Double {
        a * rawM + b
    }
}

public struct ValidationMetrics: Codable, Equatable, Sendable {
    public var count: Int
    public var biasM: Double
    public var maeM: Double
    public var rmseM: Double
    public var p95AbsM: Double
    public var maxAbsM: Double
    public var coverage: Double
}

public struct ScaleCalibrationChoice: Equatable, Sendable {
    public var model: String
    public var fit: AffineFit
    public var validation: ValidationMetrics
}

public enum MultiPointScaleCalibration {
    public static func affine(from samples: [CalibrationSample]) -> AffineFit? {
        let valid = samples.filter {
            $0.predictedDepthM.isFinite && $0.predictedDepthM > 0
                && $0.trueDistanceM.isFinite && $0.trueDistanceM > 0
        }
        guard valid.count >= 2 else { return nil }
        let n = Double(valid.count)
        let meanX = valid.reduce(0) { $0 + $1.predictedDepthM } / n
        let meanY = valid.reduce(0) { $0 + $1.trueDistanceM } / n
        var covariance = 0.0
        var variance = 0.0
        for sample in valid {
            let dx = sample.predictedDepthM - meanX
            covariance += dx * (sample.trueDistanceM - meanY)
            variance += dx * dx
        }
        guard variance > 1e-12 else { return nil }
        let a = covariance / variance
        let b = meanY - a * meanX
        guard a.isFinite, a > 0, b.isFinite else { return nil }
        return AffineFit(a: a, b: b)
    }

    public static func validate(
        fit: AffineFit,
        samples: [CalibrationSample]
    ) -> ValidationMetrics? {
        var errors: [Double] = []
        var covered = 0
        for sample in samples {
            guard sample.trueDistanceM.isFinite, sample.trueDistanceM > 0 else { continue }
            let predicted = fit.predict(sample.predictedDepthM)
            if predicted.isFinite, predicted > 0 {
                covered += 1
                errors.append(predicted - sample.trueDistanceM)
            }
        }
        guard !errors.isEmpty else { return nil }
        let n = Double(errors.count)
        let absolute = errors.map(abs).sorted()
        let bias = errors.reduce(0, +) / n
        let mae = absolute.reduce(0, +) / n
        let rmse = (errors.reduce(0) { $0 + $1 * $1 } / n).squareRoot()
        let rank = 0.95 * Double(absolute.count - 1)
        let lower = Int(rank.rounded(.down))
        let upper = Int(rank.rounded(.up))
        let fraction = rank - Double(lower)
        let p95 = absolute[lower] + (absolute[upper] - absolute[lower]) * fraction
        return ValidationMetrics(
            count: errors.count,
            biasM: bias,
            maeM: mae,
            rmseM: rmse,
            p95AbsM: p95,
            maxAbsM: absolute.last ?? 0,
            coverage: Double(covered) / Double(samples.count)
        )
    }

    public static func calibrate(
        train: [CalibrationSample],
        validation: [CalibrationSample]
    ) -> ScaleCalibrationChoice? {
        guard train.count >= 3, validation.count >= 3,
              let scale = ScaleCalibration.scale(from: train) else { return nil }
        let scaleFit = AffineFit(a: scale, b: 0)
        guard let scaleMetrics = validate(fit: scaleFit, samples: validation) else {
            return nil
        }
        var choice = ScaleCalibrationChoice(
            model: "scale", fit: scaleFit, validation: scaleMetrics
        )
        if let affine = affine(from: train),
           let affineMetrics = validate(fit: affine, samples: validation),
           scaleMetrics.rmseM > 1e-6,
           affineMetrics.rmseM <= scaleMetrics.rmseM * 0.95 {
            choice = ScaleCalibrationChoice(
                model: "affine", fit: affine, validation: affineMetrics
            )
        }
        return choice
    }
}
