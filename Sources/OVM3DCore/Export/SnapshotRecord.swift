import Foundation

public struct SnapshotIntrinsics: Codable, Equatable, Sendable {
    public var fx: Double
    public var fy: Double
    public var cx: Double
    public var cy: Double

    public init(fx: Double, fy: Double, cx: Double, cy: Double) {
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
    }

    public init(camera: CameraIntrinsics) {
        self.init(fx: camera.fx, fy: camera.fy, cx: camera.cx, cy: camera.cy)
    }
}

public struct SnapshotObject: Codable, Equatable, Sendable {
    public var trackID: Int
    public var label: String
    public var confidence: Double
    public var box: BoundingBox
    public var xyzM: [Double]
    public var distanceM: Double
    public var widthCM: Double
    public var heightCM: Double

    public init(
        trackID: Int,
        label: String,
        confidence: Double,
        box: BoundingBox,
        xyzM: [Double],
        distanceM: Double,
        widthCM: Double,
        heightCM: Double
    ) {
        self.trackID = trackID
        self.label = label
        self.confidence = confidence
        self.box = box
        self.xyzM = xyzM
        self.distanceM = distanceM
        self.widthCM = widthCM
        self.heightCM = heightCM
    }

    public init(measurement: ObjectMeasurement) {
        self.init(
            trackID: measurement.trackID,
            label: measurement.label,
            confidence: measurement.confidence,
            box: measurement.box,
            xyzM: [
                measurement.geometry.x,
                measurement.geometry.y,
                measurement.geometry.z,
            ],
            distanceM: measurement.geometry.distanceM,
            widthCM: measurement.geometry.widthCM,
            heightCM: measurement.geometry.heightCM
        )
    }

    private enum CodingKeys: String, CodingKey {
        case trackID = "track_id"
        case label
        case confidence
        case box
        case xyzM = "xyz_m"
        case distanceM = "distance_m"
        case widthCM = "width_cm"
        case heightCM = "height_cm"
    }
}

public struct SnapshotPair: Codable, Equatable, Sendable {
    public var ids: [Int]
    public var distanceM: Double

    public init(ids: [Int], distanceM: Double) {
        self.ids = ids
        self.distanceM = distanceM
    }

    public init(pair: ObjectPair) {
        self.init(ids: pair.ids, distanceM: pair.distanceM)
    }

    private enum CodingKeys: String, CodingKey {
        case ids
        case distanceM = "distance_m"
    }
}

public struct SnapshotRulerPoint: Codable, Equatable, Sendable {
    public var u: Double
    public var v: Double
    public var side: String

    public init(u: Double, v: Double, side: String) {
        self.u = u
        self.v = v
        self.side = side
    }
}

public struct SnapshotRuler: Codable, Equatable, Sendable {
    public var frameIndex: Int
    public var a: SnapshotRulerPoint
    public var b: SnapshotRulerPoint
    public var distanceM: Double
    public var deltaXM: Double
    public var deltaYM: Double
    public var deltaZM: Double

    public init(
        frameIndex: Int,
        a: SnapshotRulerPoint,
        b: SnapshotRulerPoint,
        distanceM: Double,
        deltaXM: Double,
        deltaYM: Double,
        deltaZM: Double
    ) {
        self.frameIndex = frameIndex
        self.a = a
        self.b = b
        self.distanceM = distanceM
        self.deltaXM = deltaXM
        self.deltaYM = deltaYM
        self.deltaZM = deltaZM
    }

    public init(ruler: RulerMeasurement) {
        self.init(
            frameIndex: ruler.frameIndex,
            a: SnapshotRulerPoint(
                u: ruler.pair.a.u,
                v: ruler.pair.a.v,
                side: ruler.aSide
            ),
            b: SnapshotRulerPoint(
                u: ruler.pair.b.u,
                v: ruler.pair.b.v,
                side: ruler.bSide
            ),
            distanceM: ruler.pair.distanceM,
            deltaXM: ruler.pair.deltaX,
            deltaYM: ruler.pair.deltaY,
            deltaZM: ruler.pair.deltaZ
        )
    }

    private enum CodingKeys: String, CodingKey {
        case frameIndex = "frame_index"
        case a, b
        case distanceM = "distance_m"
        case deltaXM = "delta_x_m"
        case deltaYM = "delta_y_m"
        case deltaZM = "delta_z_m"
    }
}

public struct SnapshotRecord: Codable, Equatable, Sendable {
    public static let schemaVersion = 1

    public var schemaVersion: Int
    public var timestampUTC: String
    public var source: String
    public var mode: String
    public var frameIndex: Int
    public var objects: [SnapshotObject]
    public var pairs: [SnapshotPair]
    public var rulerMeasurements: [SnapshotRuler]
    public var calibrated: Bool
    public var intrinsics: SnapshotIntrinsics
    public var imageSize: [Int]
    public var prompts: [String]
    public var depthDevice: String
    public var detectorDevice: String
    public var depthFrameIndex: Int?
    public var sensor: String?
    public var tofSeq: Int?
    public var tofAgeMS: Double?
    public var tofStatus: [Int]?
    public var depthEveryNFrames: Int
    public var scale: Double
    public var shiftM: Double

    public init(
        schemaVersion: Int = SnapshotRecord.schemaVersion,
        timestampUTC: String = SnapshotTime.now(),
        source: String = "camera",
        mode: String = "mono",
        frameIndex: Int = 0,
        objects: [SnapshotObject] = [],
        pairs: [SnapshotPair] = [],
        rulerMeasurements: [SnapshotRuler] = [],
        calibrated: Bool = false,
        intrinsics: SnapshotIntrinsics,
        imageSize: [Int],
        prompts: [String] = [],
        depthDevice: String = "CPU",
        detectorDevice: String = "CPU",
        depthFrameIndex: Int? = nil,
        sensor: String? = nil,
        tofSeq: Int? = nil,
        tofAgeMS: Double? = nil,
        tofStatus: [Int]? = nil,
        depthEveryNFrames: Int = 2,
        scale: Double = 1.0,
        shiftM: Double = 0.0
    ) {
        self.schemaVersion = schemaVersion
        self.timestampUTC = timestampUTC
        self.source = source
        self.mode = mode
        self.frameIndex = frameIndex
        self.objects = objects
        self.pairs = pairs
        self.rulerMeasurements = rulerMeasurements
        self.calibrated = calibrated
        self.intrinsics = intrinsics
        self.imageSize = imageSize
        self.prompts = prompts
        self.depthDevice = depthDevice
        self.detectorDevice = detectorDevice
        self.depthFrameIndex = depthFrameIndex
        self.sensor = sensor
        self.tofSeq = tofSeq
        self.tofAgeMS = tofAgeMS
        self.tofStatus = tofStatus
        self.depthEveryNFrames = depthEveryNFrames
        self.scale = scale
        self.shiftM = shiftM
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case timestampUTC = "timestamp_utc"
        case source
        case mode
        case frameIndex = "frame_index"
        case objects
        case pairs
        case rulerMeasurements = "ruler_measurements"
        case calibrated
        case intrinsics
        case imageSize = "image_size"
        case prompts
        case depthDevice = "depth_device"
        case detectorDevice = "detector_device"
        case depthFrameIndex = "depth_frame_index"
        case sensor
        case tofSeq = "tof_seq"
        case tofAgeMS = "tof_age_ms"
        case tofStatus = "tof_status"
        case depthEveryNFrames = "depth_every_n_frames"
        case scale
        case shiftM = "shift_m"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try container.decodeIfPresent(Int.self, forKey: .schemaVersion)
            ?? SnapshotRecord.schemaVersion
        timestampUTC = try container.decode(String.self, forKey: .timestampUTC)
        source = try container.decode(String.self, forKey: .source)
        mode = try container.decode(String.self, forKey: .mode)
        frameIndex = try container.decode(Int.self, forKey: .frameIndex)
        objects = try container.decode([SnapshotObject].self, forKey: .objects)
        pairs = try container.decode([SnapshotPair].self, forKey: .pairs)
        rulerMeasurements = try container.decode(
            [SnapshotRuler].self,
            forKey: .rulerMeasurements
        )
        calibrated = try container.decode(Bool.self, forKey: .calibrated)
        intrinsics = try container.decode(SnapshotIntrinsics.self, forKey: .intrinsics)
        imageSize = try container.decode([Int].self, forKey: .imageSize)
        prompts = try container.decode([String].self, forKey: .prompts)
        depthDevice = try container.decode(String.self, forKey: .depthDevice)
        detectorDevice = try container.decode(String.self, forKey: .detectorDevice)
        depthFrameIndex = try container.decodeIfPresent(Int.self, forKey: .depthFrameIndex)
        sensor = try container.decodeIfPresent(String.self, forKey: .sensor)
        tofSeq = try container.decodeIfPresent(Int.self, forKey: .tofSeq)
        tofAgeMS = try container.decodeIfPresent(Double.self, forKey: .tofAgeMS)
        tofStatus = try container.decodeIfPresent([Int].self, forKey: .tofStatus)
        depthEveryNFrames = try container.decode(Int.self, forKey: .depthEveryNFrames)
        scale = try container.decode(Double.self, forKey: .scale)
        shiftM = try container.decode(Double.self, forKey: .shiftM)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encode(timestampUTC, forKey: .timestampUTC)
        try container.encode(source, forKey: .source)
        try container.encode(mode, forKey: .mode)
        try container.encode(frameIndex, forKey: .frameIndex)
        try container.encode(objects, forKey: .objects)
        try container.encode(pairs, forKey: .pairs)
        try container.encode(rulerMeasurements, forKey: .rulerMeasurements)
        try container.encode(calibrated, forKey: .calibrated)
        try container.encode(intrinsics, forKey: .intrinsics)
        try container.encode(imageSize, forKey: .imageSize)
        try container.encode(prompts, forKey: .prompts)
        try container.encode(depthDevice, forKey: .depthDevice)
        try container.encode(detectorDevice, forKey: .detectorDevice)
        try encodeOptional(depthFrameIndex, forKey: .depthFrameIndex, into: &container)
        try encodeOptional(sensor, forKey: .sensor, into: &container)
        try encodeOptional(tofSeq, forKey: .tofSeq, into: &container)
        try encodeOptional(tofAgeMS, forKey: .tofAgeMS, into: &container)
        try encodeOptional(tofStatus, forKey: .tofStatus, into: &container)
        try container.encode(depthEveryNFrames, forKey: .depthEveryNFrames)
        try container.encode(scale, forKey: .scale)
        try container.encode(shiftM, forKey: .shiftM)
    }

    private func encodeOptional<T: Encodable>(
        _ value: T?,
        forKey key: CodingKeys,
        into container: inout KeyedEncodingContainer<CodingKeys>
    ) throws {
        if let value {
            try container.encode(value, forKey: key)
        } else {
            try container.encodeNil(forKey: key)
        }
    }
}

public enum SnapshotTime {
    public static func now() -> String {
        string(from: Date())
    }

    public static func string(from date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        return formatter.string(from: date)
    }
}

public enum JSONCoding {
    public static func encoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .throw
        return encoder
    }

    public static func data<T: Encodable>(_ value: T) throws -> Data {
        try encoder().encode(value)
    }
}
